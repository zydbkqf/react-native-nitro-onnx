// The word-id sentinel (P2-gaps §16): -1 means "no word", real words start at
// 0. This covered two defects that looked unrelated until the sentinel was one
// value: a 0-based adapter row lost its first word, and a caller that padded
// wordIds with 0 invented a word spanning the padding.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/word_id_sentinel_test

#include <cstdio>
#include <string>
#include <vector>

#include "TextErrors.hpp"
#include "model/IdBatchConversion.hpp"
#include "model/WordId.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
  }
}

// Returns true when the call threw INVALID_INPUT, so the assertion reads as
// "this shape is rejected" rather than "this threw something".
bool rejectsWordIds(const std::vector<std::vector<double>>& rows) {
  try {
    (void)wordIdRowsFromSpec(rows);
  } catch (const TextException& error) {
    return error.code() == TextErrorCode::InvalidInput;
  }
  return false;
}

void sentinelValue() {
  // Named, not spelled: a regression that changes the constant must not be able
  // to compile its way past this test.
  check(kNoWordId == -1, "the sentinel is -1");
}

void firstWordIsZero() {
  const Utf16Span span{0, 3};
  check(isWordPosition(0, false, span, false), "word 0 is a real position, not a placeholder");
  check(!isWordPosition(kNoWordId, false, span, false), "-1 is never a word position");
  check(!isWordPosition(-2, false, span, false), "no other negative id slips through");
}

void otherRejections() {
  // Each of these alone is enough to drop a token; the predicate must keep them
  // separate from the word-id rule so a future sentinel change cannot mask one.
  const Utf16Span span{0, 3};
  check(!isWordPosition(0, true, span, false), "a special owns no word");
  check(!isWordPosition(0, false, Utf16Span{-1, -1}, false), "a padding span owns no word");
  check(!isWordPosition(0, false, Utf16Span{3, 3}, false), "an empty span owns no word");
  check(!isWordPosition(0, false, span, true), "half a word is dropped whole");
  check(isWordPosition(7, false, span, false), "later words are admitted");
}

void conversionKeepsSign() {
  // -1 has to survive the double round trip intact: a `value < 0.0` guard
  // anywhere in this path would turn "no word" into INVALID_INPUT.
  const auto rows = wordIdRowsFromSpec({{-1.0, 0.0, 0.0, 1.0}, {-1.0, -1.0, 2.0, 2.0}});
  check(rows.size() == 2 && rows[0].size() == 4, "both rows survive the conversion");
  check(rows[0][0] == kNoWordId && rows[0][1] == 0, "-1 and 0 stay distinct after conversion");
  check(rows[0][2] == 0 && rows[0][3] == 1, "subwords of one word keep one id");
  check(rows[1][0] == kNoWordId && rows[1][2] == 2, "a fully special row converts");

  check(rejectsWordIds({{-2.0}}), "-2 is rejected, not clamped to -1");
  check(rejectsWordIds({{-1.5}}), "a non-integer is rejected");
  check(rejectsWordIds({{0.5}}), "a fractional id is rejected, not floored");
}

}  // namespace

int main() {
  sentinelValue();
  firstWordIsZero();
  otherRejections();
  conversionKeepsSign();
  if (g_failures == 0) {
    std::printf("word_id_sentinel_test: ok\n");
    return 0;
  }
  std::fprintf(stderr, "word_id_sentinel_test: %d failure(s)\n", g_failures);
  return 1;
}