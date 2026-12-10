#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace nitro::onnx::text {

// Extended grapheme cluster boundaries (UAX #29) over a UTF-8 string, expressed
// as UTF-16 code unit offsets. Punctuation restoration needs these to decide
// whether a predicted insertion point is a visible character boundary: a
// position inside a ZWJ emoji or a combining mark sequence must be dropped
// rather than snapped (design §5.2, §3.9).
enum class GraphemeStatus {
  Ok,
  InvalidUtf8,
  /** More than INT32_MAX UTF-16 units; the public offsets could not hold it. */
  OffsetOverflow,
};

struct GraphemeBoundaries {
  GraphemeStatus status = GraphemeStatus::Ok;
  size_t errorByte = 0;
  /** 0 … utf16Length, strictly increasing. Empty only on error. */
  std::vector<int32_t> offsets;
};

// Stateful utf8proc walk (Unicode 9.0 rules, including RI parity and GB11), so
// the result matches what a platform segmenter reports.
GraphemeBoundaries graphemeBoundaries(std::string_view utf8);

// Binary search over the table above; returns false for malformed input.
bool isGraphemeBoundary(const GraphemeBoundaries& boundaries, int32_t utf16Offset);

}  // namespace nitro::onnx::text
