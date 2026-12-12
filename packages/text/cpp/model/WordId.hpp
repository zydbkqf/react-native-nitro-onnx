#pragma once

#include <cstdint>

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

// The one word-id convention, shared by the text path and the caller-supplied
// `TokenIdBatch` path: -1 means "no word", real words are numbered from 0.
// 0 cannot double as the sentinel because 0 is a legal first word - while the
// two shared a value, every row silently lost its first word.
inline constexpr std::int32_t kNoWordId = -1;

// Whether a token position may carry a label. Kept as a named predicate so the
// rule has one home: a token that starts the first word must pass, and that is
// exactly the case a `wordId > 0` test used to reject.
inline bool isWordPosition(std::int32_t wordId, bool special, Utf16Span span, bool incomplete) {
  return wordId >= 0 && !special && span.start >= 0 && span.end > span.start && !incomplete;
}

}  // namespace nitro::onnx::text