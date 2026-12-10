#include "punctuation/PunctuationVocab.hpp"

#include <algorithm>
#include <cctype>

#include "utf8proc.h"

namespace nitro::onnx::text {
namespace {

std::string lowerAscii(std::string_view token) {
  std::string out(token);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

bool isBracketed(std::string_view token) {
  if (token.size() < 2) return false;
  const char first = token.front();
  const char last = token.back();
  return (first == '[' && last == ']') || (first == '<' && last == '>');
}

bool isSpace(char c) { return c == ' ' || c == '\t' || c == '\f' || c == '\v'; }

/** Number of code points in a token; -1 when it is not well-formed UTF-8. */
int32_t codePointCount(std::string_view token) {
  const auto* bytes = reinterpret_cast<const utf8proc_uint8_t*>(token.data());
  const auto total = static_cast<utf8proc_ssize_t>(token.size());
  int32_t count = 0;
  size_t pos = 0;
  while (pos < token.size()) {
    utf8proc_int32_t cp = 0;
    const utf8proc_ssize_t step = utf8proc_iterate(bytes + pos, total - static_cast<utf8proc_ssize_t>(pos), &cp);
    if (step < 0) return -1;
    ++count;
    pos += static_cast<size_t>(step);
    if (count > 1) return count;  // caller only distinguishes 1 from "more"
  }
  return count;
}

/** First code point of a valid single-code-point token. */
int32_t singleCodePoint(std::string_view token) {
  utf8proc_int32_t cp = 0;
  utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(token.data()),
                   static_cast<utf8proc_ssize_t>(token.size()), &cp);
  return cp;
}

struct Entry {
  std::string token;
  bool hasId = false;
  int64_t id = 0;
};

bool parseId(std::string_view field, int64_t* out) {
  if (field.empty()) return false;
  int64_t value = 0;
  for (char c : field) {
    if (c < '0' || c > '9') return false;
    if (value > (9007199254740991LL - (c - '0')) / 10) return false;
    value = value * 10 + (c - '0');
  }
  *out = value;
  return true;
}

}  // namespace

int32_t PunctuationVocab::idFor(int32_t codePoint) const {
  const auto it = positionalIds.find(codePoint);
  if (it != positionalIds.end()) return it->second;
  return unkId;
}

VocabParseResult parsePunctuationVocab(std::string_view utf8) {
  VocabParseResult result;
  std::vector<Entry> entries;

  size_t lineNumber = 0;
  size_t pos = 0;
  while (pos <= utf8.size()) {
    const size_t end = utf8.find('\n', pos);
    const size_t lineEnd = end == std::string_view::npos ? utf8.size() : end;
    std::string_view line = utf8.substr(pos, lineEnd - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    ++lineNumber;

    // Fields: token, optional id; anything else is a format error.
    std::vector<std::string_view> fields;
    size_t i = 0;
    while (i < line.size()) {
      while (i < line.size() && isSpace(line[i])) ++i;
      if (i >= line.size()) break;
      const size_t start = i;
      while (i < line.size() && !isSpace(line[i])) ++i;
      fields.push_back(line.substr(start, i - start));
    }

    if (fields.empty() || fields[0].front() == '#') {
      if (end == std::string_view::npos) break;
      pos = end + 1;
      continue;
    }
    if (fields.size() > 2) {
      result.status = VocabStatus::InvalidLine;
      result.errorLine = lineNumber;
      return result;
    }
    Entry entry;
    entry.token = std::string(fields[0]);
    if (fields.size() == 2) {
      entry.hasId = true;
      if (!parseId(fields[1], &entry.id)) {
        result.status = VocabStatus::InvalidLine;
        result.errorLine = lineNumber;
        return result;
      }
    }
    entries.push_back(std::move(entry));

    if (end == std::string_view::npos) break;
    pos = end + 1;
  }

  const size_t count = entries.size();
  const bool anyId = std::any_of(entries.begin(), entries.end(), [](const Entry& e) { return e.hasId; });
  if (anyId) {
    for (const Entry& entry : entries) {
      if (!entry.hasId) {
        result.status = VocabStatus::InvalidLine;
        result.errorLine = 0;
        return result;
      }
    }
    std::vector<bool> seen(count, false);
    for (const Entry& entry : entries) {
      if (entry.id < 0 || entry.id >= static_cast<int64_t>(count) || seen[static_cast<size_t>(entry.id)]) {
        result.status = VocabStatus::NonContiguousIds;
        result.errorLine = 0;
        return result;
      }
      seen[static_cast<size_t>(entry.id)] = true;
    }
  }

  PunctuationVocab& vocab = result.vocab;
  vocab.tokens.assign(count, std::string());
  for (size_t index = 0; index < count; ++index) {
    const Entry& entry = entries[index];
    const int64_t id = anyId ? entry.id : static_cast<int64_t>(index);
    vocab.tokens[static_cast<size_t>(id)] = entry.token;
  }

  for (size_t id = 0; id < count; ++id) {
    const std::string& token = vocab.tokens[id];
    const std::string lowered = lowerAscii(token);
    if (lowered == "[pad]" || lowered == "<pad>") {
      vocab.padId = static_cast<int32_t>(id);
      continue;
    }
    if (lowered == "[unk]" || lowered == "<unk>") {
      vocab.unkId = static_cast<int32_t>(id);
      continue;
    }
    if (isBracketed(token)) continue;  // other special tokens carry no position
    const int32_t codePoints = codePointCount(token);
    if (codePoints < 0) {
      result.status = VocabStatus::InvalidUtf8;
      result.errorLine = 0;
      return result;
    }
    if (codePoints != 1) {
      result.status = VocabStatus::MultiCodePointToken;
      result.errorLine = 0;
      return result;
    }
    const int32_t cp = singleCodePoint(token);
    if (vocab.positionalIds.find(cp) == vocab.positionalIds.end()) {
      vocab.positionalIds.emplace(cp, static_cast<int32_t>(id));
    }
  }
  return result;
}

}  // namespace nitro::onnx::text
