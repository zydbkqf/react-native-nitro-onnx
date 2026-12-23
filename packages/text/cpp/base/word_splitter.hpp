#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace nitro::onnx::text {

// One word token from the base splitter. `text` is a copy because callers
// (lemma / readability) need the bytes after the source string is gone.
struct WordToken {
  std::string text;
  int32_t start = -1;  // UTF-16 code units, half-open
  int32_t end = -1;
};

enum class WordSplitStatus { Ok, InvalidUtf8, OffsetOverflow };

struct WordSplitResult {
  WordSplitStatus status = WordSplitStatus::Ok;
  size_t errorByte = 0;
  std::vector<WordToken> tokens;
};

// Rule-based word splitter shared by Lemma and Readability (P1 §5.3, §5.6):
// utf8proc letter / number / mark categories, with an apostrophe allowed only
// between two word characters. Hyphens, CJK punctuation and whitespace all
// separate tokens; pure punctuation never produces a token.
WordSplitResult splitWords(std::string_view utf8);

/**
 * Whether the slice holds any letter / number / mark code point. Pure
 * punctuation and whitespace return false; used to skip structural tokens
 * instead of recovering a mark after them.
 */
bool containsWordChar(std::string_view utf8);

}  // namespace nitro::onnx::text
