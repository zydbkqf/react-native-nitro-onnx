#include "readability/syllables.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>

#include <utf8proc.h>

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

namespace {

bool isAsciiLetter(char c) {
  const auto uch = static_cast<unsigned char>(c);
  return (uch >= 'a' && uch <= 'z') || (uch >= 'A' && uch <= 'Z');
}

bool isAsciiDigit(char c) { return c >= '0' && c <= '9'; }

bool isAsciiVowel(char c) {
  switch (static_cast<char>(std::tolower(static_cast<unsigned char>(c)))) {
    case 'a':
    case 'e':
    case 'i':
    case 'o':
    case 'u':
    case 'y': return true;
    default: return false;
  }
}

std::string asciiLower(std::string_view value) {
  std::string lower;
  lower.reserve(value.size());
  for (char c : value) {
    lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return lower;
}

std::string trim(std::string_view value) {
  size_t start = 0;
  size_t end = value.size();
  while (start < end && std::isspace(static_cast<unsigned char>(value[start])) != 0) ++start;
  while (end > start && std::isspace(static_cast<unsigned char>(value[end - 1])) != 0) --end;
  return std::string(value.substr(start, end - start));
}

}  // namespace

SyllableDictionaryStatus SyllableCounter::loadDictionary(std::string_view bytes) {
  if (validateUtf8(bytes) != OffsetMapStatus::Ok) {
    return SyllableDictionaryStatus::InvalidUtf8;
  }

  std::map<std::string, int> parsed;
  size_t lineNumber = 0;
  size_t pos = 0;
  while (pos <= bytes.size()) {
    const size_t newline = bytes.find('\n', pos);
    const size_t end = newline == std::string_view::npos ? bytes.size() : newline;
    std::string line = trim(bytes.substr(pos, end - pos));
    pos = end + 1;
    ++lineNumber;
    if (line.empty() || line[0] == '#') continue;

    const size_t tab = line.find('\t');
    if (tab == std::string::npos) return SyllableDictionaryStatus::InvalidLine;
    const std::string word = trim(std::string_view(line).substr(0, tab));
    const std::string countText = trim(std::string_view(line).substr(tab + 1));
    if (word.empty() || countText.empty()) return SyllableDictionaryStatus::InvalidLine;

    int count = 0;
    for (char c : countText) {
      if (!isAsciiDigit(c)) return SyllableDictionaryStatus::InvalidCount;
      count = count * 10 + (c - '0');
      if (count > 64) return SyllableDictionaryStatus::InvalidCount;
    }
    if (count <= 0) return SyllableDictionaryStatus::InvalidCount;

    const std::string key = asciiLower(word);
    if (!parsed.emplace(key, count).second) return SyllableDictionaryStatus::DuplicateEntry;
  }
  dictionary_ = std::move(parsed);
  return SyllableDictionaryStatus::Ok;
}

int SyllableCounter::countByRule(std::string_view segment) const {
  int groups = 0;
  bool previousVowel = false;
  bool hasLetter = false;
  for (char c : segment) {
    if (!isAsciiLetter(c)) {
      previousVowel = false;
      continue;
    }
    hasLetter = true;
    const bool vowel = isAsciiVowel(c);
    if (vowel && !previousVowel) ++groups;
    previousVowel = vowel;
  }
  if (!hasLetter) return 0;

  const auto lower = asciiLower(segment);
  if (lower.size() > 2 && groups > 1 && lower.back() == 'e') {
    --groups;
  }
  // Frozen rule: a trailing "-le" adds one syllable (little, table).
  if (lower.size() >= 2 && lower.compare(lower.size() - 2, 2, "le") == 0) {
    ++groups;
  }
  return std::max(groups, 1);
}

int SyllableCounter::count(const std::string& token) const {
  const auto exact = dictionary_.find(asciiLower(token));
  if (exact != dictionary_.end()) return exact->second;

  const auto countSegment = [this](std::string_view segment) {
    if (segment.empty()) return 0;
    const auto hit = dictionary_.find(asciiLower(segment));
    if (hit != dictionary_.end()) return hit->second;
    if (isAsciiDigit(segment[0]) &&
        std::all_of(segment.begin(), segment.end(), isAsciiDigit)) {
      return 0;
    }
    return countByRule(segment);
  };

  // Split on apostrophes first: "don't" is don + t, each counted separately.
  int total = 0;
  size_t segmentStart = 0;
  size_t byte = 0;
  while (byte < token.size()) {
    const bool asciiApostrophe = token[byte] == '\'';
    const bool typographicApostrophe =
        token.compare(byte, 3, "\xE2\x80\x99") == 0;
    if (!asciiApostrophe && !typographicApostrophe) {
      ++byte;
      continue;
    }
    total += countSegment(std::string_view(token).substr(segmentStart, byte - segmentStart));
    byte += asciiApostrophe ? 1 : 3;
    segmentStart = byte;
  }
  total += countSegment(std::string_view(token).substr(segmentStart));
  return total;
}

}  // namespace nitro::onnx::text
