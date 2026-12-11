// Caller-supplied sentence spans (P2-gaps §7.1). detectSentences() never
// segments, so every rule that keeps its output sliceable lives here and is
// checked without a model or a Nitro runtime.

#include <cstdio>
#include <string>
#include <vector>

#include "base/sentence_spans.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

void checkError(const std::vector<SentenceSpanIn>& spans, int64_t length, SpanCheckError expected,
                size_t expectedIndex, const char* what) {
  const SpanCheck result = checkSentenceSpans(spans, length);
  if (result.error != expected || result.index != expectedIndex) {
    std::fprintf(stderr, "FAIL: %s (error=%d index=%zu, expected %d at %zu)\n", what,
                 static_cast<int>(result.error), result.index, static_cast<int>(expected),
                 expectedIndex);
    ++g_failures;
  }
}

void testAccepting() {
  checkError({}, 0, SpanCheckError::Ok, 0, "empty segment list is valid");
  checkError({}, 42, SpanCheckError::Ok, 0, "empty list is valid for non-empty text");
  checkError({{0, 5}}, 5, SpanCheckError::Ok, 0, "whole text");
  // Gaps are allowed: a caller may drop whitespace between sentences.
  checkError({{0, 4}, {6, 10}}, 10, SpanCheckError::Ok, 0, "gap between spans");
  // Touching spans share a boundary without overlapping.
  checkError({{0, 4}, {4, 10}}, 10, SpanCheckError::Ok, 0, "adjacent spans");
}

void testRejecting() {
  checkError({{5, 2}}, 10, SpanCheckError::Reversed, 0, "reversed span");
  checkError({{3, 3}}, 10, SpanCheckError::Empty, 0, "empty span");
  checkError({{0, 5}, {4, 4}}, 10, SpanCheckError::Empty, 1, "empty second span");
  checkError({{-1, 4}}, 10, SpanCheckError::OutOfRange, 0, "negative start");
  checkError({{0, 11}}, 10, SpanCheckError::OutOfRange, 0, "end past the text");
  checkError({{0, 5}, {5, 12}}, 10, SpanCheckError::OutOfRange, 1, "second span past the text");
  checkError({{0, 6}, {4, 8}}, 10, SpanCheckError::Overlap, 1, "overlapping spans");
  // A span that starts before its predecessor starts also ends up overlapping,
  // because the predecessor is non-empty.
  checkError({{4, 6}, {2, 5}}, 10, SpanCheckError::Overlap, 1, "backwards ordering");
  // Zero-length text accepts only the empty list; anything else is out of range.
  checkError({{0, 1}}, 0, SpanCheckError::OutOfRange, 0, "span against empty text");
}

void testDetail() {
  const SpanCheck reversed = checkSentenceSpans({{5, 2}}, 10);
  check(reversed.detail() == "segments[0] ends before it starts", "reversed detail");
  const SpanCheck overlap = checkSentenceSpans({{0, 6}, {4, 8}}, 10);
  check(overlap.detail() == "segments[1] starts before the previous span ends", "overlap detail");
  const SpanCheck ok = checkSentenceSpans({{0, 4}}, 4);
  check(ok.detail().empty(), "ok has no detail");
}

}  // namespace

int main() {
  testAccepting();
  testRejecting();
  testDetail();

  if (g_failures == 0) {
    std::printf("sentence_spans_test: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "sentence_spans_test: %d failure(s)\n", g_failures);
  return 1;
}