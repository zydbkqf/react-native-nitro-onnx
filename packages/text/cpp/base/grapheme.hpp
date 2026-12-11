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
// rather than snapped (design §5.2, §3.9). Language detection uses the same
// walk to count visible characters for `minLength` (P2-gaps §7.2).
enum class GraphemeStatus {
  Ok,
  InvalidUtf8,
  /** More than INT32_MAX UTF-16 units; the public offsets could not hold it. */
  OffsetOverflow,
};

/**
 * Revision of the rules above, as a value that can go into provenance: the
 * table makes `minLength` reproducible, so the result must say which table
 * produced it. `grapheme_test` asserts this matches the vendored utf8proc's
 * own Unicode version instead of trusting a hand-written string.
 */
inline constexpr const char* kGraphemeRevision = "unicode-15.1.0";

struct GraphemeBoundaries {
  GraphemeStatus status = GraphemeStatus::Ok;
  size_t errorByte = 0;
  /** 0 … utf16Length, strictly increasing. Empty only on error. */
  std::vector<int32_t> offsets;
};

// Stateful utf8proc walk (RI parity and GB11 included), so the result matches
// what a platform segmenter reports.
GraphemeBoundaries graphemeBoundaries(std::string_view utf8);

/**
 * Number of extended grapheme clusters, i.e. visible characters. -1 when the
 * input is not well-formed UTF-8: callers validate first, so a negative value
 * means the validation was skipped, not that the text is odd.
 */
int64_t graphemeCount(std::string_view utf8);

// Binary search over the table above; returns false for malformed input.
bool isGraphemeBoundary(const GraphemeBoundaries& boundaries, int32_t utf16Offset);

}  // namespace nitro::onnx::text
