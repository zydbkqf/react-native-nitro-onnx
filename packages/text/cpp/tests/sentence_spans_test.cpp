// Caller-supplied sentence spans (P2-gaps §7.1). detectSentences() never
// segments, so every rule that keeps `sentence.text === text.slice(start, end)`
// true lives here and is checked without a model or a Nitro runtime.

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

void checkError(const std::vector<SentenceSpanIn>& spans, const std::string& text, SpanCheckError expected,
                size_t expectedIndex, const char* what) {
  const SpanCheck result = checkSentenceSpans(spans, text);
  if (result.error != expected || result.index != expectedIndex) {
    std::fprintf(stderr, "FAIL: %s (error=%d index=%zu, expected %d at %zu)\n", what,
                 static_cast<int>(result.error), result.index, static_cast<int>(expected),
                 expectedIndex);
    ++g_failures;
  }
}

void testAccepting() {
  checkError({}, "", SpanCheckError::Ok, 0, "empty segment list is valid");
  checkError({}, "abc", SpanCheckError::Ok, 0, "empty list is valid for non-empty text");
  checkError({{0, 5}}, "abcde", SpanCheckError::Ok, 0, "whole text");
  // Gaps are allowed: a caller may drop whitespace between sentences.
  checkError({{0, 4}, {6, 10}}, "abcdefghij", SpanCheckError::Ok, 0, "gap between spans");
  // Touching spans share a boundary without overlapping.
  checkError({{0, 4}, {4, 10}}, "abcdefghij", SpanCheckError::Ok, 0, "adjacent spans");
}

void testRejecting() {
  checkError({{5, 2}}, "abcdefghij", SpanCheckError::Reversed, 0, "reversed span");
  checkError({{3, 3}}, "abcdefghij", SpanCheckError::Empty, 0, "empty span");
  checkError({{0, 5}, {4, 4}}, "abcdefghij", SpanCheckError::Empty, 1, "empty second span");
  checkError({{-1, 4}}, "abcdefghij", SpanCheckError::OutOfRange, 0, "negative start");
  checkError({{0, 11}}, "abcdefghij", SpanCheckError::OutOfRange, 0, "end past the text");
  checkError({{0, 5}, {5, 12}}, "abcdefghij", SpanCheckError::OutOfRange, 1, "second span past the text");
  checkError({{0, 6}, {4, 8}}, "abcdefghij", SpanCheckError::Overlap, 1, "overlapping spans");
  // A span that starts before its predecessor starts also ends up overlapping,
  // because the predecessor is non-empty.
  checkError({{4, 6}, {2, 5}}, "abcdefghij", SpanCheckError::Overlap, 1, "backwards ordering");
  // Zero-length text accepts only the empty list; anything else is out of range.
  checkError({{0, 1}}, "", SpanCheckError::OutOfRange, 0, "span against empty text");
}

// "A😀B": the emoji is one code point filling UTF-16 units [1, 3). A bound at 2
// would give JS a lone high surrogate, which `utf8SliceUtf16` cannot represent
// (it returns a shorter slice instead), so the identity would silently break.
void testCodePointBoundaries() {
  const std::string text = "A\xF0\x9F\x98\x80" "B";

  checkError({{0, 1}}, text, SpanCheckError::Ok, 0, "ascii before the pair");
  checkError({{1, 3}}, text, SpanCheckError::Ok, 0, "exactly the pair");
  checkError({{3, 4}}, text, SpanCheckError::Ok, 0, "ascii after the pair");
  checkError({{0, 4}}, text, SpanCheckError::Ok, 0, "whole text");
  checkError({{0, 1}, {3, 4}}, text, SpanCheckError::Ok, 0, "spans around the pair");

  checkError({{0, 2}}, text, SpanCheckError::BoundaryInsideCodePoint, 0, "end inside the pair");
  checkError({{1, 2}}, text, SpanCheckError::BoundaryInsideCodePoint, 0, "end at the high surrogate");
  checkError({{2, 3}}, text, SpanCheckError::BoundaryInsideCodePoint, 0, "start at the low surrogate");
  checkError({{2, 4}}, text, SpanCheckError::BoundaryInsideCodePoint, 0, "start inside the pair");
  checkError({{0, 1}, {2, 4}}, text, SpanCheckError::BoundaryInsideCodePoint, 1,
             "second span starts inside the pair");

  const SpanCheck inside = checkSentenceSpans({{0, 2}}, text);
  check(inside.detail() == "segments[0] splits a code point at offset 2", "boundary detail names the offset");
}

// Grapheme clusters are not required: "☺" + U+FE0F is one visible character in
// two code points, and a span may end between them because the slice stays exact.
void testGraphemeSplitIsAllowed() {
  const std::string text = "\xE2\x98\xBA\xEF\xB8\x8F" "x";
  checkError({{0, 1}}, text, SpanCheckError::Ok, 0, "between base and variation selector");
  checkError({{1, 2}}, text, SpanCheckError::Ok, 0, "between selector and ascii");
}

void testDetail() {
  const SpanCheck reversed = checkSentenceSpans({{5, 2}}, "abcdefghij");
  check(reversed.detail() == "segments[0] ends before it starts", "reversed detail");
  const SpanCheck overlap = checkSentenceSpans({{0, 6}, {4, 8}}, "abcdefghij");
  check(overlap.detail() == "segments[1] starts before the previous span ends", "overlap detail");
  const SpanCheck ok = checkSentenceSpans({{0, 4}}, "abcd");
  check(ok.detail().empty(), "ok has no detail");
}

}  // namespace

int main() {
  testAccepting();
  testRejecting();
  testCodePointBoundaries();
  testGraphemeSplitIsAllowed();
  testDetail();

  if (g_failures == 0) {
    std::printf("sentence_spans_test: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "sentence_spans_test: %d failure(s)\n", g_failures);
  return 1;
}