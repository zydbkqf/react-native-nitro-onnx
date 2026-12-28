#include "hunspell/hunspell_adapter.hpp"

#include <algorithm>
#include <fstream>
#include <cmath>
#include <utility>

#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "hunspell.hxx"

namespace nitro::onnx::text {

namespace {

// The API is word-level: a token beyond this many code points is treated as a
// malformed non-word, so the O(n·m) distance matrix cannot be sized for a
// paragraph-length query.
constexpr size_t kMaxQueryCodePoints = 128;

// Decodes UTF-8 into code points; the caller has already validated the input,
// so a malformed sequence is treated as one opaque unit rather than an error.
std::vector<char32_t> decodeCodePoints(const std::string& text) {
  std::vector<char32_t> points;
  points.reserve(text.size());
  size_t index = 0;
  while (index < text.size()) {
    const unsigned char lead = static_cast<unsigned char>(text[index]);
    size_t length = 1;
    char32_t value = lead;
    if (lead >= 0xF0) {
      length = 4;
      value = lead & 0x07;
    } else if (lead >= 0xE0) {
      length = 3;
      value = lead & 0x0F;
    } else if (lead >= 0xC0) {
      length = 2;
      value = lead & 0x1F;
    }
    if (index + length > text.size()) {
      length = 1;
      value = lead;
    } else {
      for (size_t offset = 1; offset < length; offset++) {
        value = (value << 6) | (static_cast<unsigned char>(text[index + offset]) & 0x3F);
      }
    }
    points.push_back(value);
    index += length;
  }
  return points;
}

// Damerau-Levenshtein over code points, including adjacent transposition. The
// matrix is O(n·m) with a rolling pair of rows; inputs are single words, so the
// simple full table is both faster and easier to trust.
int32_t editDistance(const std::vector<char32_t>& left, const std::vector<char32_t>& right) {
  const size_t rows = left.size() + 1;
  const size_t columns = right.size() + 1;
  std::vector<int32_t> table(rows * columns, 0);
  for (size_t row = 0; row < rows; row++) {
    table[row * columns] = static_cast<int32_t>(row);
  }
  for (size_t column = 0; column < columns; column++) {
    table[column] = static_cast<int32_t>(column);
  }
  for (size_t row = 1; row < rows; row++) {
    for (size_t column = 1; column < columns; column++) {
      const int32_t cost = left[row - 1] == right[column - 1] ? 0 : 1;
      int32_t best = std::min({table[(row - 1) * columns + column] + 1,
                               table[row * columns + column - 1] + 1,
                               table[(row - 1) * columns + column - 1] + cost});
      if (row > 1 && column > 1 && left[row - 1] == right[column - 2] && left[row - 2] == right[column - 1]) {
        best = std::min(best, table[(row - 2) * columns + column - 2] + 1);
      }
      table[row * columns + column] = best;
    }
  }
  return table[(rows - 1) * columns + columns - 1];
}

}  // namespace

struct HunspellAdapter::Impl {
  explicit Impl(const std::string& affPath, const std::string& dicPath)
      : hunspell(affPath.c_str(), dicPath.c_str()) {}

  // Hunspell's constructor reports failure lazily; every dictionary it could
  // not parse shows up as an object that spells nothing.
  Hunspell hunspell;
};

HunspellAdapter::~HunspellAdapter() = default;

std::unique_ptr<HunspellAdapter> HunspellAdapter::create(const std::string& affPath, const std::string& dicPath) {
  // Hunspell reports a bad dictionary only through behaviour, not through a
  // status code, so the pair is checked for readability up front: a missing
  // half of the pair is a config problem (design §6.3), not a model failure.
  const auto ensureReadable = [](const std::string& path, const char* what) {
    std::ifstream probe(path, std::ios::binary);
    if (!probe) {
      throw TextException(TextErrorCode::ConfigInvalid, std::string(what) + " file is not readable: " + path);
    }
  };
  ensureReadable(affPath, "aff");
  ensureReadable(dicPath, "dic");

  auto adapter = std::unique_ptr<HunspellAdapter>(new HunspellAdapter());
  try {
    adapter->impl_ = std::make_unique<Impl>(affPath, dicPath);
  } catch (const std::exception& error) {
    throw TextException(TextErrorCode::ModelLoadFailed, std::string("hunspell rejected the dictionary: ") + error.what());
  }
  return adapter;
}

bool HunspellAdapter::check(const std::string& word) const {
  std::unique_lock lock(mutex_);
  return impl_->hunspell.spell(word) != 0;
}

std::vector<SpellHit> HunspellAdapter::suggest(const std::string& word, size_t limit) const {
  if (limit == 0) {
    return {};
  }

  // Hunspell mutates the query string while suggesting, so it gets a copy.
  std::string query = word;
  std::vector<std::string> candidates;
  {
    std::unique_lock lock(mutex_);
    candidates = impl_->hunspell.suggest(query);
  }

  const std::vector<char32_t> input = decodeCodePoints(word);
  if (input.empty() || input.size() > kMaxQueryCodePoints) {
    return {};
  }

  std::vector<SpellHit> hits;
  hits.reserve(candidates.size());
  for (const auto& candidate : candidates) {
    if (candidate.empty() || candidate == word) {
      continue;
    }
    // Hunspell proposes phrases ("char set") for unknown words; the API is
    // word-level, so a candidate with internal whitespace is not a word.
    bool hasWhitespace = false;
    for (char character : candidate) {
      if (character == ' ' || character == '\t' || character == '\n') {
        hasWhitespace = true;
        break;
      }
    }
    if (hasWhitespace) {
      continue;
    }
    const std::vector<char32_t> target = decodeCodePoints(candidate);
    if (target.size() > kMaxQueryCodePoints) {
      continue;
    }
    SpellHit hit;
    hit.word = candidate;
    hit.distance = editDistance(input, target);
    const size_t longest = std::max(input.size(), target.size());
    // Clamped: a very different candidate must not score below 0.
    hit.score = longest == 0 ? 1.0 : std::max(0.0, 1.0 - static_cast<double>(hit.distance) / static_cast<double>(longest));
    hits.push_back(std::move(hit));
  }

  std::sort(hits.begin(), hits.end(), [](const SpellHit& left, const SpellHit& right) {
    if (left.score != right.score) {
      return left.score > right.score;
    }
    if (left.distance != right.distance) {
      return left.distance < right.distance;
    }
    return left.word < right.word;
  });
  if (hits.size() > limit) {
    hits.resize(limit);
  }
  return hits;
}

}  // namespace nitro::onnx::text
