#include "jieba/jieba_adapter.hpp"

#include <cstdlib>
#include <cmath>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "base/utf8_offset.hpp"
#include "cppjieba/DictTrie.hpp"
#include "cppjieba/HMMModel.hpp"
#include "cppjieba/MixSegment.hpp"

namespace nitro::onnx::text {
namespace {

bool readable(const std::string& path) {
  if (path.empty()) return false;
  std::ifstream probe(path, std::ios::binary);
  return probe.good();
}

// Splits on individual delimiter characters without collapsing repeats: two
// consecutive separators produce an empty column. This mirrors cppjieba's own
// limonp::Split, which does not collapse whitespace either.
std::vector<std::string> splitOn(const std::string& src, const char* sep) {
  std::vector<std::string> out;
  size_t start = 0;
  while (true) {
    size_t end = src.find_first_of(sep, start);
    if (end == std::string::npos) {
      out.push_back(src.substr(start));
      break;
    }
    out.push_back(src.substr(start, end - start));
    start = end + 1;
  }
  return out;
}

std::string trimLine(const std::string& line) {
  size_t b = line.find_first_not_of(" \t\r");
  if (b == std::string::npos) return {};
  size_t e = line.find_last_not_of(" \t\r");
  return line.substr(b, e - b + 1);
}

bool decodeableWord(const std::string& word) {
  if (word.empty()) return false;
  return validateUtf8(word) == OffsetMapStatus::Ok;
}

// Main dictionary: every non-empty line is `word freq tag`, three fields joined
// by a single ASCII space. Leading/trailing spaces, tabs and \r are trimmed by
// trimLine; an internal tab stays part of the field. Consecutive spaces are
// rejected, but this is not stricter than the library: cppjieba's own Split
// keeps the empty column and fails its column-count XCHECK, so the precheck
// only fails earlier with a clean TextException instead of an abort.
bool mainDictLooksValid(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.good()) return false;
  std::string line;
  size_t entries = 0;
  while (std::getline(ifs, line)) {
    const std::string trimmed = trimLine(line);
    if (trimmed.empty()) continue;
    const std::vector<std::string> cols = splitOn(trimmed, " ");
    if (cols.size() != 3) return false;
    if (!decodeableWord(cols[0])) return false;
    char* end = nullptr;
    const double freq = std::strtod(cols[1].c_str(), &end);
    if (end == cols[1].c_str() || !std::isfinite(freq)) return false;
    ++entries;
  }
  return entries > 0;
}

// User dictionary: one/two/three columns are accepted by cppjieba; only the
// leading word has to be decodable UTF-8.
bool userDictLooksValid(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.good()) return false;
  std::string line;
  while (std::getline(ifs, line)) {
    const std::string trimmed = trimLine(line);
    if (trimmed.empty()) continue;
    const std::vector<std::string> cols = splitOn(trimmed, " ");
    if (cols.size() < 1 || cols.size() > 3) return false;
    if (!decodeableWord(cols[0])) return false;
  }
  return true;
}

// HMM model: start-probability row plus four transition rows, each four space
// columns; the four emission maps are comma separated and left to the library.
bool hmmLooksValid(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.good()) return false;
  std::string line;
  size_t headerRows = 0;
  while (headerRows < 5 && std::getline(ifs, line)) {
    const std::string trimmed = trimLine(line);
    if (trimmed.empty() || trimmed[0] == '#') continue;
    const std::vector<std::string> cols = splitOn(trimmed, " ");
    if (cols.size() != 4) return false;
    ++headerRows;
  }
  return headerRows == 5;
}

}  // namespace

struct JiebaSegmenter::Impl {
  std::optional<cppjieba::DictTrie> dict;
  std::optional<cppjieba::HMMModel> model;
  std::optional<cppjieba::MixSegment> segmenter;
};

JiebaSegmenter::JiebaSegmenter() : impl_(std::make_unique<Impl>()) {}
JiebaSegmenter::~JiebaSegmenter() = default;

bool JiebaSegmenter::loaded() const { return impl_->segmenter.has_value(); }

JiebaResult JiebaSegmenter::load(const std::string& dictPath,
                                const std::string& hmmPath,
                                const std::string& userDictPath) {
  JiebaResult result;
  impl_->segmenter.reset();
  impl_->model.reset();
  impl_->dict.reset();

  if (!readable(dictPath) || !mainDictLooksValid(dictPath)) {
    result.status = JiebaStatus::DictLoadFailed;
    return result;
  }
  if (!readable(hmmPath) || !hmmLooksValid(hmmPath)) {
    result.status = JiebaStatus::HmmLoadFailed;
    return result;
  }
  if (!userDictPath.empty()) {
    for (const std::string& userPath : splitOn(userDictPath, "|;")) {
      if (userPath.empty()) continue;
      if (!readable(userPath) || !userDictLooksValid(userPath)) {
        result.status = JiebaStatus::UserDictLoadFailed;
        return result;
      }
    }
  }

  try {
    impl_->dict.emplace(dictPath, userDictPath);
    impl_->model.emplace(hmmPath);
    impl_->segmenter.emplace(&*impl_->dict, &*impl_->model);
  } catch (const std::exception&) {
    impl_->segmenter.reset();
    impl_->model.reset();
    impl_->dict.reset();
    result.status = JiebaStatus::DictLoadFailed;
    return result;
  }
  return result;
}

JiebaResult JiebaSegmenter::segment(std::string_view input, bool hmm) {
  JiebaResult result;
  if (!loaded()) {
    // Callers gate this on `loaded()`; reaching here is a binding bug.
    result.status = JiebaStatus::DictLoadFailed;
    return result;
  }

  std::vector<std::pair<std::string, std::string>> tagged;
  impl_->segmenter->Tag(std::string(input), tagged);

  std::vector<ByteSpan> spans;
  spans.reserve(tagged.size());
  size_t cursor = 0;
  for (const auto& entry : tagged) {
    const std::string& word = entry.first;
    size_t at = input.find(word, cursor);
    if (at == std::string_view::npos) {
      result.status = JiebaStatus::InvalidUtf8Input;
      result.errorByte = cursor;
      result.tokens.clear();
      return result;
    }
    // cppjieba may drop separator runs it filtered out; the gap is not a word,
    // so the cursor jumps over it instead of inventing a token.
    cursor = at + word.size();
    spans.push_back(ByteSpan{at, cursor});
  }

  OffsetMapResult mapped = mapUtf8SpansToUtf16(input, spans);
  if (mapped.status != OffsetMapStatus::Ok) {
    result.status =
        mapped.status == OffsetMapStatus::InvalidUtf8
            ? JiebaStatus::InvalidUtf8Input
            : JiebaStatus::OffsetMismatch;
    result.errorByte = mapped.errorByte;
    result.tokens.clear();
    return result;
  }

  result.tokens.reserve(tagged.size());
  for (size_t i = 0; i < tagged.size(); ++i) {
    SegToken token;
    token.span = mapped.spans[i];
    token.text = std::move(tagged[i].first);
    token.tag = std::move(tagged[i].second);
    result.tokens.push_back(std::move(token));
  }
  return result;
}

}  // namespace nitro::onnx::text
