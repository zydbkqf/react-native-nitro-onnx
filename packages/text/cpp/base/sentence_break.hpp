#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace nitro::onnx::text {

// Sentence spans in UTF-16 code units of the original string, see P0-design §4.7.
enum class SentenceBreakStatus { Ok, InvalidUtf8, OffsetOverflow };

struct SentenceSpan {
  int32_t start = -1;
  int32_t end = -1;
};

struct SentenceBreakResult {
  SentenceBreakStatus status = SentenceBreakStatus::Ok;
  size_t errorByte = 0;
  std::vector<SentenceSpan> spans;
};

// Splits text into sentences using the UAX #29 subset fixed in §4.7.
// Inter-sentence whitespace is not part of any span.
SentenceBreakResult splitSentences(std::string_view utf8);

}  // namespace nitro::onnx::text
