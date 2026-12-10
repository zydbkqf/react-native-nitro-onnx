#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

// One model-sized slice of the input. Byte ranges are UTF-8 into the original
// text, UTF-16 ranges are for edit positions; `codePoints` is what `maxChars`
// limits (the char-level vocabulary counts code points, design §5.2).
struct PunctuationChunk {
  size_t byteStart = 0;
  size_t byteEnd = 0;
  int32_t utf16Start = 0;
  int32_t utf16End = 0;
  size_t codePoints = 0;
};

enum class PunctuationChunkStatus {
  Ok,
  InvalidUtf8,
  /** Word spans reversed / outside the text. */
  InvalidSpan,
  /** One word token is longer than `maxCodePoints` (maps to INPUT_TOO_LONG). */
  TokenTooLong,
};

struct PunctuationChunkResult {
  PunctuationChunkStatus status = PunctuationChunkStatus::Ok;
  size_t errorByte = 0;
  std::vector<PunctuationChunk> chunks;
};

// Splits the input at word boundaries only: a chunk never ends inside a word,
// so jieba's boundary flags stay valid for the model frontend. Whitespace
// between words has no boundary flag to protect, so an over-long gap is split
// at code point boundaries instead of failing. Over-long *words* fail — the
// design refuses a second-level split because it would change those flags.
PunctuationChunkResult chunkPunctuationInput(std::string_view utf8,
                                             const std::vector<Utf16Span>& wordSpans,
                                             size_t maxCodePoints);

}  // namespace nitro::onnx::text
