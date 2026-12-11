#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace nitro::onnx::text {

// Validation for caller-supplied sentence spans (P2-gaps §7.1).
//
// `detectSentences()` takes the segmentation from the caller instead of calling
// the segmenter, so the spans arrive unchecked. The rules are strict on
// purpose: a span past the end or overlapping its predecessor would silently
// produce text that is not a sentence, and the result carries offsets a caller
// will slice with.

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
};

struct SpanCheck {
  SpanCheckError error = SpanCheckError::Ok;
  /** Index of the offending span; 0 when `error` is Ok. */
  size_t index = 0;

  /** Human-readable reason, empty when Ok. Goes into the INVALID_INPUT detail. */
  std::string detail() const;
};

/**
 * Checks the spans against `utf16Length` in order. Empty input is valid: a
 * caller may legitimately hand over text that segmented into nothing.
 */
SpanCheck checkSentenceSpans(const std::vector<SentenceSpanIn>& spans, int64_t utf16Length);

}  // namespace nitro::onnx::text