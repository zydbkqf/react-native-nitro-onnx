#include "completion/trie_completer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace nitro::onnx::text {

namespace {

// Decodes one code point and advances `offset`. Invalid sequences are reported
// so a broken dictionary fails the load instead of producing a half-built trie.
bool decodeCodePoint(const std::string& input, size_t& offset, char32_t& codePoint) {
  const size_t length = input.size();
  if (offset >= length) {
    return false;
  }
  const unsigned char lead = static_cast<unsigned char>(input[offset]);
  size_t extra = 0;
  char32_t value = 0;
  if (lead < 0x80) {
    codePoint = lead;
    offset += 1;
    return true;
  } else if ((lead & 0xE0) == 0xC0) {
    extra = 1;
    value = lead & 0x1F;
  } else if ((lead & 0xF0) == 0xE0) {
    extra = 2;
    value = lead & 0x0F;
  } else if ((lead & 0xF8) == 0xF0) {
    extra = 3;
    value = lead & 0x07;
  } else {
    return false;
  }
  if (offset + extra >= length) {
    return false;
  }
  for (size_t index = 1; index <= extra; index++) {
    const unsigned char continuation = static_cast<unsigned char>(input[offset + index]);
    if ((continuation & 0xC0) != 0x80) {
      return false;
    }
    value = (value << 6) | (continuation & 0x3F);
  }
  // Reject overlong forms and surrogates: neither can be part of a real word.
  if ((extra == 1 && value < 0x80) || (extra == 2 && value < 0x800) || (extra == 3 && value < 0x10000) ||
      (value >= 0xD800 && value <= 0xDFFF) || value > 0x10FFFF) {
    return false;
  }
  codePoint = value;
  offset += extra + 1;
  return true;
}

bool isSpace(char character) {
  return character == ' ' || character == '\t' || character == '\r';
}

bool isNumericField(const std::string& field) {
  if (field.empty()) {
    return false;
  }
  for (char character : field) {
    if (!std::isdigit(static_cast<unsigned char>(character)) && character != '.') {
      return false;
    }
  }
  return true;
}

// One dictionary line: `word [freq [tag]]`, the shape jieba dictionaries and
// hand-written lists both use. Only the first two fields matter; the tag is
// ignored because completion scores by frequency alone.
bool parseLine(const std::string& line, std::string& word, double& frequency) {
  size_t start = 0;
  while (start < line.size() && isSpace(line[start])) {
    start++;
  }
  if (start >= line.size() || line[start] == '#') {
    return false;
  }

  size_t wordEnd = start;
  while (wordEnd < line.size() && !isSpace(line[wordEnd])) {
    wordEnd++;
  }
  word = line.substr(start, wordEnd - start);

  frequency = 0.0;
  size_t fieldStart = wordEnd;
  while (fieldStart < line.size() && isSpace(line[fieldStart])) {
    fieldStart++;
  }
  if (fieldStart >= line.size()) {
    return true;
  }
  size_t fieldEnd = fieldStart;
  while (fieldEnd < line.size() && !isSpace(line[fieldEnd])) {
    fieldEnd++;
  }
  const std::string field = line.substr(fieldStart, fieldEnd - fieldStart);
  if (isNumericField(field)) {
    frequency = std::strtod(field.c_str(), nullptr);
  }
  return true;
}

}  // namespace

CompleterError TrieCompleter::build(const std::string& dictionary) {
  nodes_.clear();
  entries_.clear();
  maxFrequency_ = 0.0;
  // Node 0 is the root and always exists, so an empty dictionary is "no words".
  nodes_.emplace_back();

  size_t lineStart = 0;
  while (lineStart < dictionary.size()) {
    size_t lineEnd = dictionary.find('\n', lineStart);
    if (lineEnd == std::string::npos) {
      lineEnd = dictionary.size();
    }
    const std::string line = dictionary.substr(lineStart, lineEnd - lineStart);
    lineStart = lineEnd + 1;

    std::string word;
    double frequency = 0.0;
    if (!parseLine(line, word, frequency)) {
      continue;
    }

    size_t offset = 0;
    uint32_t node = 0;
    while (offset < word.size()) {
      char32_t codePoint = 0;
      if (!decodeCodePoint(word, offset, codePoint)) {
        return CompleterError::InvalidLine;
      }
      // emplace_back can reallocate nodes_, so the map reference is taken
      // again after the push instead of being held across it.
      const auto& next = nodes_[node].next;
      const auto found = next.find(codePoint);
      if (found == next.end()) {
        nodes_.emplace_back();
        const uint32_t created = static_cast<uint32_t>(nodes_.size() - 1);
        nodes_[node].next.emplace(codePoint, created);
        node = created;
      } else {
        node = found->second;
      }
    }

    // Duplicates keep the higher frequency: merging a user dictionary onto a
    // base dictionary must not make a frequent word look rare.
    if (nodes_[node].terminal != kNoEntry) {
      entries_[nodes_[node].terminal].frequency = std::max(entries_[nodes_[node].terminal].frequency, frequency);
    } else {
      entries_.push_back(CompletionEntry{word, frequency});
      nodes_[node].terminal = entries_.size() - 1;
    }
    maxFrequency_ = std::max(maxFrequency_, frequency);
  }

  if (entries_.empty()) {
    return CompleterError::EmptyDictionary;
  }
  return CompleterError::None;
}

CompletionHit TrieCompleter::makeHit(size_t entryIndex) const {
  const CompletionEntry& entry = entries_[entryIndex];
  CompletionHit hit;
  hit.text = entry.text;
  hit.frequency = entry.frequency;
  // Normalised to [0, 1] against the most frequent entry (design §8.11); an
  // all-zero dictionary scores everything 0 instead of dividing by zero.
  hit.score = maxFrequency_ > 0.0 ? entry.frequency / maxFrequency_ : 0.0;
  return hit;
}

std::vector<CompletionHit> TrieCompleter::complete(const std::string& prefix, size_t limit) const {
  if (limit == 0 || entries_.empty()) {
    return {};
  }

  uint32_t node = 0;
  size_t offset = 0;
  while (offset < prefix.size()) {
    char32_t codePoint = 0;
    if (!decodeCodePoint(prefix, offset, codePoint)) {
      return {};
    }
    const auto& next = nodes_[node].next;
    const auto found = next.find(codePoint);
    if (found == next.end()) {
      return {};
    }
    node = found->second;
  }

  // Explicit DFS stack: a deep dictionary chain must not recurse into the call
  // stack. Terminals below the subtree are collected, then only the top `limit`
  // are sorted, so a full-dictionary prefix does not pay O(n log n) per query.
  std::vector<uint32_t> stack;
  stack.push_back(node);
  std::vector<CompletionHit> hits;
  while (!stack.empty()) {
    const uint32_t current = stack.back();
    stack.pop_back();
    const Node& entry = nodes_[current];
    if (entry.terminal != kNoEntry) {
      hits.push_back(makeHit(entry.terminal));
    }
    for (const auto& child : entry.next) {
      stack.push_back(child.second);
    }
  }

  // Frequency descending, then dictionary order (UTF-8 byte order matches code
  // point order), which is the tie rule of design §8.11.
  const auto rank = [](const CompletionHit& left, const CompletionHit& right) {
    if (left.frequency != right.frequency) {
      return left.frequency > right.frequency;
    }
    return left.text < right.text;
  };
  if (hits.size() > limit) {
    std::partial_sort(hits.begin(), hits.begin() + static_cast<std::ptrdiff_t>(limit), hits.end(), rank);
    hits.resize(limit);
  } else {
    std::sort(hits.begin(), hits.end(), rank);
  }
  return hits;
}

}  // namespace nitro::onnx::text
