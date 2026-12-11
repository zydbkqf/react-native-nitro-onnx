#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace nitro::onnx::text {

// Validation for caller-supplied sentence spans (P2-gaps §7.1).
//
// `detectSentences()` takes the segmentation from the caller instead of calling
// the segmenter, so the spans arrive unchecked. The rules are strict on
// purpose: the result is published as `text.slice(start, end)`, and a span that
// does not describe a real slice of the input would make that identity false.

/** One half-open UTF-16 span, same unit as the tokenizer offsets (§4.2). */
struct SentenceSpanIn {
  int32_t start = 0;
  int32_t end = 0;
};

enum class SpanCheckError {
  Ok,
  /** `start > end`: the caller swapped the fields. */
  Reversed,
  /** `start == end`: an empty sentence is not a sentence. */
  Empty,
  /** A bound is negative or past the end of the text. */
  OutOfRange,
  /** `start` lies before the previous span's `end`. */
  Overlap,
  /**
   * A bound falls inside a UTF-16 surrogate pair, i.e. inside one code point.
   * `text.slice(start, end)` would then hold half a character and no longer
   * equal the span the native side reports, so this is rejected rather than
   * snapped to the nearest boundary.
   */
  BoundaryInsideCodePoint,
};

struct SpanCheck {
  SpanCheckError error = SpanCheckError::Ok;
  /** Index of the offending span; 0 when `error` is Ok. */
  size_t index = 0;
  /** Offending UTF-16 offset, only meaningful for BoundaryInsideCodePoint. */
  int32_t offset = 0;

  /** Human-readable reason, empty when Ok. Goes into the INVALID_INPUT detail. */
  std::string detail() const;
};

/**
 * Checks the spans against `utf8` in order: structure first (reversed, empty,
 * out of range, overlap), then code point boundaries. Empty input is valid: a
 * caller may legitimately hand over text that segmented into nothing.
 *
 * Grapheme cluster boundaries are deliberately *not* required — splitting
 * between an emoji and its variation selector is legal and the slice is still
 * exact. `utf8` must be well-formed; a malformed sequence surfaces as
 * OutOfRange, because every caller validates the text before this point.
 */
SpanCheck checkSentenceSpans(const std::vector<SentenceSpanIn>& spans, std::string_view utf8);

}  // namespace nitro::onnx::text