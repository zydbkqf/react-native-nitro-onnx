// Extended grapheme cluster boundaries (UAX #29) used by punctuation restore
// (P1 §5.2, §3.9).

#include <cstdio>
#include <string>
#include <vector>

#include "base/grapheme.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

void checkOffsets(const GraphemeBoundaries& boundaries, const std::vector<int32_t>& expected, const char* what) {
  check(boundaries.status == GraphemeStatus::Ok, what);
  if (boundaries.status != GraphemeStatus::Ok) {
    std::fprintf(stderr, "  status=%d errorByte=%zu\n", static_cast<int>(boundaries.status), boundaries.errorByte);
    return;
  }
  if (boundaries.offsets != expected) {
    std::fprintf(stderr, "FAIL: %s offsets=", what);
    for (const int32_t value : boundaries.offsets) std::fprintf(stderr, "%d ", value);
    std::fprintf(stderr, "expected=");
    for (const int32_t value : expected) std::fprintf(stderr, "%d ", value);
    std::fprintf(stderr, "\n");
    ++g_failures;
  }
}

void testEmptyAndAscii() {
  checkOffsets(graphemeBoundaries(""), {0}, "empty");
  checkOffsets(graphemeBoundaries("abc"), {0, 1, 2, 3}, "ascii");
}

void testCombiningMarks() {
  // "e" + COMBINING ACUTE ACCENT: one visible character.
  checkOffsets(graphemeBoundaries("e\xCC\x81"), {0, 2}, "single combining mark");
  checkOffsets(graphemeBoundaries("a\xCC\x81\xCC\x82"), {0, 3}, "stacked combining marks");
  checkOffsets(graphemeBoundaries("a\xCC\x81"
                                 "b"),
               {0, 2, 3}, "combining mark then base");
}

void testEmojiSequences() {
  // U+1F468 ZWJ U+1F469 ZWJ U+1F467 ZWJ U+1F466: 11 UTF-16 units, one cluster.
  const std::string family = "\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6";
  checkOffsets(graphemeBoundaries(family), {0, 11}, "ZWJ family");
  checkOffsets(graphemeBoundaries("a" + family + "b"), {0, 1, 12, 13}, "family inside ascii");

  // "☺" + VARIATION SELECTOR-16.
  checkOffsets(graphemeBoundaries("\xE2\x98\xBA\xEF\xB8\x8F"), {0, 2}, "variation selector");

  // Two regional indicators: one flag, 4 UTF-16 units.
  checkOffsets(graphemeBoundaries("\xF0\x9F\x87\xA8\xF0\x9F\x87\xB3"), {0, 4}, "regional indicator pair");
  // Three indicators: pair + single.
  checkOffsets(graphemeBoundaries("\xF0\x9F\x87\xA8\xF0\x9F\x87\xB3\xF0\x9F\x87\xA8"), {0, 4, 6},
               "odd regional indicators");
}

void testControlAndHangul() {
  // CR × LF stays one cluster (GB3); the newline breaks elsewhere.
  checkOffsets(graphemeBoundaries("a\r\nb"), {0, 1, 3, 4}, "crlf");
  // Hangul jamo L + V + T join into one syllable.
  checkOffsets(graphemeBoundaries("\xE1\x84\x80\xE1\x85\xA1\xE1\x86\xA8"), {0, 3}, "hangul jamo");
}

void testInvalidUtf8() {
  const GraphemeBoundaries broken = graphemeBoundaries("abc\xFF");
  check(broken.status == GraphemeStatus::InvalidUtf8, "invalid utf8 status");
  check(broken.errorByte == 3, "invalid utf8 error byte");
  check(broken.offsets.empty(), "invalid utf8 leaves no table");
  check(!isGraphemeBoundary(broken, 0), "invalid table rejects boundaries");
}

void testLookup() {
  const GraphemeBoundaries family = graphemeBoundaries("a\xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7\xE2\x80\x8D\xF0\x9F\x91\xA6"
                                                      "b");
  check(isGraphemeBoundary(family, 0), "lookup start");
  check(isGraphemeBoundary(family, 1), "lookup before family");
  check(!isGraphemeBoundary(family, 2), "inside family (surrogate)");
  check(!isGraphemeBoundary(family, 6), "inside family (ZWJ)");
  check(isGraphemeBoundary(family, 12), "lookup after family");
  check(isGraphemeBoundary(family, 13), "lookup end");
  check(!isGraphemeBoundary(family, 14), "past end");
  check(!isGraphemeBoundary(family, -1), "negative");
}

}  // namespace

int main() {
  testEmptyAndAscii();
  testCombiningMarks();
  testEmojiSequences();
  testControlAndHangul();
  testInvalidUtf8();
  testLookup();

  if (g_failures == 0) {
    std::printf("grapheme_test: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "grapheme_test: %d failure(s)\n", g_failures);
  return 1;
}
