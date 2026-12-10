#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace nitro::onnx::text {

// P1-E7: abbreviation table used by sentence segmentation. Terms are matched
// case-insensitively against the ASCII word immediately before a period.
enum class AbbreviationAction { Suppress, Allow };

enum class AbbreviationParseStatus {
  Ok,
  InvalidUtf8,
  EmptyTable,
  InvalidColumnCount,
  InvalidAction,
  DuplicateEntry,
  ContradictoryEntry,
};

struct AbbreviationEntry {
  std::string term;      // normalized: lowercase, no trailing period
  std::string language;  // primary BCP-47 tag, lowercase; empty = all languages
  AbbreviationAction action = AbbreviationAction::Suppress;
};

// Read-only table. Custom tables fully replace the builtin one; they are never
// merged (see dev/P1-extend.md §5.1).
class AbbreviationDictionary {
 public:
  static AbbreviationDictionary builtinEnglish();

  // Parses the three-column text format. On failure `out` is left empty and
  // `errorLine` is the 1-based line number (0 when not line-specific).
  static AbbreviationParseStatus parse(std::string_view utf8,
                                       AbbreviationDictionary& out,
                                       size_t& errorLine);

  bool empty() const { return entries_.empty(); }

  // `term` is the raw ASCII word before the period; matching is case-insensitive
  // and ignores any trailing periods.
  bool shouldSuppress(std::string_view term, std::string_view primaryLanguage) const;

 private:
  std::vector<AbbreviationEntry> entries_;
};

// Builtin tables only, lowercase primary tags: v1 is {"en"}.
std::vector<std::string> availableBuiltinLanguages();

bool isAsciiPrimaryTag(std::string_view tag);

}  // namespace nitro::onnx::text
