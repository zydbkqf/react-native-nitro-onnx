// Pure punctuation row decode: subword aggregation, raw->contract labelMap
// remap, pure-punctuation/whitespace skip and the finite-value guard. No
// session, adapter or ONNX Runtime, so it links the model_pure library.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/punctuation_decode_test

#include <array>
#include <cmath>
#include <cstdio>
#include <optional>
#include <vector>

#include "model/ModelContract.hpp"
#include "model/PunctuationDecode.hpp"
#include "model/TokenDecoding.hpp"
#include "TextErrors.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

const std::vector<std::string> kContractLabels = {"none", "comma", "period", "question", "exclamation"};
// Raw 0 QUESTIONMARK -> 3, 1 EXLAMATIONMARK -> 4, 2 COMMA -> 1, 3 O -> 0, 4 PERIOD -> 2.
const std::vector<std::int32_t> kLabelMap = {3, 4, 1, 0, 2};

struct RowInput {
  std::vector<std::int32_t> wordIds;
  std::vector<Utf16Span> offsets;
  std::vector<std::uint8_t> specialMask;
  std::vector<float> logits;  // sequence * classes, row-major
};

std::vector<WordPrediction> decode(const RowInput& in, const std::string& text,
                                   NerAggregation aggregation, Activation activation = Activation::None) {
  const size_t sequence = in.wordIds.size();
  const size_t classes = 5;
  std::vector<std::int32_t> incomplete;
  return aggregatePunctRow(in.logits.data(), sequence, classes, in.wordIds, in.offsets,
                           &in.specialMask, incomplete, text, activation, aggregation, kContractLabels,
                           kLabelMap);
}

// One real word split into two subwords: "ca" [0,2), "t" [2,3).
RowInput twoSubwords(const std::array<float, 5>& first, const std::array<float, 5>& second) {
  RowInput in;
  in.wordIds = {0, 0};
  in.offsets = {Utf16Span{0, 2}, Utf16Span{2, 3}};
  in.specialMask = {0, 0};
  for (const float v : first) in.logits.push_back(v);
  for (const float v : second) in.logits.push_back(v);
  return in;
}

void testLabelMapRemap() {
  // Raw winner 4 (PERIOD) -> contract 2 (period).
  auto period = twoSubwords({0.1f, 0.0f, 0.0f, 0.0f, 0.9f}, {0.1f, 0.0f, 0.0f, 0.0f, 0.9f});
  const auto words = decode(period, "cat", NerAggregation::First);
  check(words.size() == 1, "one word emits one prediction");
  check(words[0].labelId == 2 && words[0].label == "period", "raw PERIOD remaps to contract period");

  // Raw winner 1 (EXLAMATIONMARK) -> contract 4 (exclamation).
  auto excl = twoSubwords({0.0f, 0.9f, 0.0f, 0.0f, 0.1f}, {0.0f, 0.9f, 0.0f, 0.0f, 0.1f});
  const auto exclWords = decode(excl, "cat", NerAggregation::First);
  check(exclWords.size() == 1 && exclWords[0].labelId == 4 && exclWords[0].label == "exclamation",
        "raw EXLAMATIONMARK remaps to contract exclamation");

  // Raw winner 3 (O) -> contract 0 (none): no punctuation to insert.
  auto none = twoSubwords({0.0f, 0.0f, 0.0f, 0.9f, 0.1f}, {0.0f, 0.0f, 0.0f, 0.9f, 0.1f});
  const auto noneWords = decode(none, "cat", NerAggregation::First);
  check(noneWords.size() == 1 && noneWords[0].labelId == 0 && noneWords[0].label == "none",
        "raw O remaps to contract none");
}

void testAggregationDeterminism() {
  // First subword favours class 2 (COMMA -> contract 1), second favours class 4
  // (PERIOD -> contract 2) more strongly so Max picks the second.
  RowInput in;
  in.wordIds = {0, 0};
  in.offsets = {Utf16Span{0, 2}, Utf16Span{2, 3}};
  in.specialMask = {0, 0};
  const std::array<float, 5> first{0.0f, 0.0f, 0.9f, 0.0f, 0.1f};
  const std::array<float, 5> second{0.0f, 0.0f, 0.2f, 0.0f, 0.95f};
  for (const float v : first) in.logits.push_back(v);
  for (const float v : second) in.logits.push_back(v);

  const auto firstW = decode(in, "cat", NerAggregation::First);
  check(firstW.size() == 1 && firstW[0].labelId == 1, "First keeps the opening subword's label");

  const auto maxW = decode(in, "cat", NerAggregation::Max);
  check(maxW.size() == 1 && maxW[0].labelId == 2, "Max takes the per-dimension winning class");

  // Simple averages: class 2 = 0.5, class 4 = 0.5 tie; strict greater-than keeps
  // the lower raw id, 2 -> contract 1.
  const auto simpleW = decode(in, "cat", NerAggregation::Simple);
  check(simpleW.size() == 1 && simpleW[0].labelId == 1, "Simple averages before argmax");

  // Repeating the same aggregation is deterministic.
  const auto simpleAgain = decode(in, "cat", NerAggregation::Simple);
  check(simpleAgain.size() == simpleW.size() && simpleAgain[0].labelId == simpleW[0].labelId,
        "Simple aggregation is deterministic");
}

void testPurePunctuationSkipped() {
  RowInput in;
  // A comma token and a letter word; the pure punctuation token must not predict.
  in.wordIds = {0, 1};
  in.offsets = {Utf16Span{0, 1}, Utf16Span{1, 4}};
  in.specialMask = {0, 0};
  // Comma raw winner would be COMMA; the letter word stays O.
  for (const float v : std::array<float, 5>{0.0f, 0.0f, 0.9f, 0.0f, 0.1f}) in.logits.push_back(v);
  for (const float v : std::array<float, 5>{0.0f, 0.0f, 0.0f, 0.9f, 0.1f}) in.logits.push_back(v);

  const auto words = decode(in, ",cat", NerAggregation::First);
  check(words.size() == 1 && words[0].labelId == 0, "pure punctuation token produces no prediction");
}

void testNonFiniteRejected() {
  RowInput in = twoSubwords({0.0f, 0.0f, std::nanf(""), 0.0f, 0.1f},
                            {0.0f, 0.0f, 0.1f, 0.0f, 0.9f});
  bool rejected = false;
  try {
    decode(in, "cat", NerAggregation::First);
  } catch (const TextException& e) {
    rejected = e.code() == TextErrorCode::InferenceFailed;
  }
  check(rejected, "a non-finite score is rejected, not passed to the output");
}

void testLabelMapMismatch() {
  RowInput in = twoSubwords({0.1f, 0.0f, 0.0f, 0.0f, 0.9f}, {0.1f, 0.0f, 0.0f, 0.0f, 0.9f});
  std::vector<std::int32_t> badMap{3, 4, 1, 0};  // four entries for five classes
  bool rejected = false;
  try {
    const size_t sequence = in.wordIds.size();
    std::vector<std::int32_t> incomplete;
    aggregatePunctRow(in.logits.data(), sequence, 5, in.wordIds, in.offsets, &in.specialMask,
                      incomplete, "cat", Activation::None, NerAggregation::First, kContractLabels, badMap);
  } catch (const TextException& e) {
    rejected = e.code() == TextErrorCode::ModelContractMismatch;
  }
  check(rejected, "a labelMap that does not match the class axis is rejected");
}

}  // namespace

int main() {
  testLabelMapRemap();
  testAggregationDeterminism();
  testPurePunctuationSkipped();
  testNonFiniteRejected();
  testLabelMapMismatch();

  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("punctuation_decode_test ok\n");
  return 0;
}
