#include "base/abbreviation_dictionary.hpp"

#include <utf8proc.h>

#include <cctype>
#include <map>
#include <utility>

namespace nitro::onnx::text {
namespace {

constexpr std::string_view kKeySeparator = "\x1f";

std::string toLowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (char c : s) {
    if (c >= 'A' && c <= 'Z') {
      out.push_back(static_cast<char>(c - 'A' + 'a'));
    } else {
      out.push_back(c);
    }
  }
  return out;
}

std::string primaryTag(std::string_view tag) {
  const size_t dash = tag.find('-');
  std::string out = toLowerAscii(dash == std::string_view::npos ? tag : tag.substr(0, dash));
  return out;
}

std::string trimAsciiSpaces(std::string_view s) {
  size_t begin = 0;
  size_t end = s.size();
  while (begin < end && (s[begin] == ' ' || s[begin] == '\t')) ++begin;
  while (end > begin && (s[end - 1] == ' ' || s[end - 1] == '\t')) --end;
  return std::string(s.substr(begin, end - begin));
}

std::string normalizeTerm(std::string_view term) {
  std::string out = toLowerAscii(trimAsciiSpaces(term));
  while (!out.empty() && out.back() == '.') out.pop_back();
  return out;
}

bool validUtf8(std::string_view text) {
  size_t i = 0;
  while (i < text.size()) {
    utf8proc_int32_t cp = 0;
    const utf8proc_ssize_t len =
        utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data() + i),
                         static_cast<utf8proc_ssize_t>(text.size() - i), &cp);
    if (len < 0) return false;
    i += static_cast<size_t>(len);
  }
  return true;
}

AbbreviationParseStatus parseAction(std::string_view raw, AbbreviationAction& out) {
  const std::string value = toLowerAscii(trimAsciiSpaces(raw));
  if (value == "suppress") {
    out = AbbreviationAction::Suppress;
    return AbbreviationParseStatus::Ok;
  }
  if (value == "allow") {
    out = AbbreviationAction::Allow;
    return AbbreviationParseStatus::Ok;
  }
  return AbbreviationParseStatus::InvalidAction;
}

void addBuiltin(AbbreviationDictionary& dict) {
  // Only the en table exists in v1. Terms carry no trailing period.
  static const char* const kTerms[] = {
      "mr",   "mrs",  "ms",   "dr",   "prof", "sr",   "jr",   "st",   "inc",
      "ltd",  "co",   "corp", "llc",  "etc",  "e.g",  "i.e",  "vs",   "fig",
      "no",   "dept", "univ", "assn", "bros", "ph.d", "m.d",  "u.s",  "u.k",
      "phd",  "md",   "ba",   "eg",   "ie",   "uk",
      "a.m",  "p.m",  "jan",  "feb",  "mar",  "apr",  "jun",  "jul",  "aug",
      "sep",  "sept", "oct",  "nov",  "dec",
  };
  AbbreviationDictionary built;
  std::string builtinSource;
  builtinSource.reserve(sizeof(kTerms) / sizeof(kTerms[0]) * 8);
  for (const char* term : kTerms) {
    builtinSource += term;
    builtinSource += "\ten\n";
  }
  size_t errorLine = 0;
  (void)AbbreviationDictionary::parse(builtinSource, built, errorLine);
  dict = std::move(built);
}

}  // namespace

bool isAsciiPrimaryTag(std::string_view tag) {
  if (tag.size() < 2 || tag.size() > 8) return false;
  for (char c : tag) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    if (!ok) return false;
  }
  return true;
}

std::vector<std::string> availableBuiltinLanguages() { return {"en"}; }

AbbreviationDictionary AbbreviationDictionary::builtinEnglish() {
  AbbreviationDictionary dict;
  addBuiltin(dict);
  return dict;
}

AbbreviationParseStatus AbbreviationDictionary::parse(std::string_view utf8,
                                                      AbbreviationDictionary& out,
                                                      size_t& errorLine) {
  out.entries_.clear();
  errorLine = 0;
  if (!validUtf8(utf8)) return AbbreviationParseStatus::InvalidUtf8;

  std::map<std::string, AbbreviationAction> seen;
  size_t lineNumber = 0;
  size_t pos = 0;
  while (pos <= utf8.size()) {
    const size_t eol = utf8.find('\n', pos);
    const size_t lineEnd = eol == std::string_view::npos ? utf8.size() : eol;
    std::string_view line = utf8.substr(pos, lineEnd - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    ++lineNumber;

    const std::string trimmed = trimAsciiSpaces(line);
    if (!trimmed.empty() && trimmed[0] != '#') {
      std::vector<std::string> columns;
      size_t start = 0;
      while (true) {
        const size_t tab = trimmed.find('\t', start);
        columns.push_back(trimAsciiSpaces(
            std::string_view(trimmed).substr(start, tab == std::string::npos ? std::string::npos
                                                                             : tab - start)));
        if (tab == std::string::npos) break;
        start = tab + 1;
      }

      if (columns.size() > 3) {
        errorLine = lineNumber;
        return AbbreviationParseStatus::InvalidColumnCount;
      }

      AbbreviationEntry entry;
      entry.term = normalizeTerm(columns[0]);
      if (entry.term.empty()) {
        errorLine = lineNumber;
        return AbbreviationParseStatus::InvalidColumnCount;
      }
      if (columns.size() >= 2 && !columns[1].empty()) {
        entry.language = primaryTag(columns[1]);
        if (!isAsciiPrimaryTag(entry.language)) {
          errorLine = lineNumber;
          return AbbreviationParseStatus::InvalidColumnCount;
        }
      }
      if (columns.size() == 3) {
        const auto status = parseAction(columns[2], entry.action);
        if (status != AbbreviationParseStatus::Ok) {
          errorLine = lineNumber;
          return status;
        }
      }

      const std::string key = entry.term + std::string(kKeySeparator) + entry.language;
      const auto it = seen.find(key);
      if (it != seen.end()) {
        errorLine = lineNumber;
        return it->second == entry.action ? AbbreviationParseStatus::DuplicateEntry
                                          : AbbreviationParseStatus::ContradictoryEntry;
      }
      seen.emplace(key, entry.action);
      out.entries_.push_back(std::move(entry));
    }

    if (eol == std::string_view::npos) break;
    pos = eol + 1;
  }

  if (out.entries_.empty()) return AbbreviationParseStatus::EmptyTable;
  return AbbreviationParseStatus::Ok;
}

bool AbbreviationDictionary::shouldSuppress(std::string_view term,
                                            std::string_view primaryLanguage) const {
  const std::string normalized = normalizeTerm(term);
  if (normalized.empty()) return false;
  const std::string lang = primaryTag(primaryLanguage);

  const AbbreviationEntry* best = nullptr;
  size_t bestScope = 0;  // 0 = global, 1 = language-specific
  for (const AbbreviationEntry& entry : entries_) {
    if (entry.term != normalized) continue;
    if (!entry.language.empty() && entry.language != lang) continue;
    const size_t scope = entry.language.empty() ? 0 : 1;
    if (best == nullptr || scope > bestScope) {
      best = &entry;
      bestScope = scope;
    }
  }
  return best != nullptr && best->action == AbbreviationAction::Suppress;
}

}  // namespace nitro::onnx::text
