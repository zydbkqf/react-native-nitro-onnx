// Post-process seams for the classifier / token-classifier / encoder engines.
// These are the rules the engines apply after the session returns: top-K
// trimming, tie order, subword aggregation, argmax, the finite-value guard and
// the similarity batch precondition. Pure functions, so they run without a
// session or ONNX Runtime.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/engine_postprocess_test

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

#include "model/EnginePostProcess.hpp"
#include "model/ModelContract.hpp"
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

bool near(float a, float b, float eps = 1e-5f) {
  return std::fabs(a - b) <= eps;
}

// Runs `body` and reports whether it raised an InferenceFailed error.
bool throwsInferenceFailed(const std::function<void()>& body) {
  try {
    body();
  } catch (const TextException& error) {
    return error.code() == TextErrorCode::InferenceFailed;
  }
  return false;
}

// ---------------------------------------------------------------------------
// Finite-value guard
// ---------------------------------------------------------------------------

void testRequireFiniteAcceptsFinite() {
  const std::vector<float> finite{0.1f, -0.25f, 3.0f, 0.0f};
  bool passed = true;
  try {
    requireFinite(finite.data(), finite.size(), "probe");
  } catch (const TextException&) {
    passed = false;
  }
  check(passed, "a finite row passes the guard");
}

void testRequireFiniteRejectsNan() {
  std::vector<float> values{0.1f, std::numeric_limits<float>::quiet_NaN(), 0.3f};
  check(throwsInferenceFailed([&] { requireFinite(values.data(), values.size(), "probe"); }),
        "a NaN row is rejected as InferenceFailed");
}

void testRequireFiniteRejectsInfinity() {
  std::vector<float> plusInf{0.1f, std::numeric_limits<float>::infinity(), 0.3f};
  check(throwsInferenceFailed([&] { requireFinite(plusInf.data(), plusInf.size(), "probe"); }),
        "a +Inf row is rejected as InferenceFailed");
  std::vector<float> minusInf{0.1f, -std::numeric_limits<float>::infinity(), 0.3f};
  check(throwsInferenceFailed([&] { requireFinite(minusInf.data(), minusInf.size(), "probe"); }),
        "a -Inf row is rejected as InferenceFailed");
}

// ---------------------------------------------------------------------------
// Classifier ranking / keep
// ---------------------------------------------------------------------------

void testKeepCount() {
  check(classifierKeep(5, 3, false) == 3, "topK keeps the requested count");
  check(classifierKeep(5, 10, false) == 5, "topK over the class count is capped");
  check(classifierKeep(5, 3, true) == 5, "all keeps every class");
  check(classifierKeep(0, 3, false) == 0, "empty row keeps nothing");
}

void testRankDescendingAndTieOrder() {
  // Scores: class 0 = 0.2, class 1 = 0.9, class 2 = 0.5, class 3 = 0.9.
  const std::vector<float> activated{0.2f, 0.9f, 0.5f, 0.9f};
  const auto row = rankClassifyRow(activated, 4);
  check(row.size() == 4, "ranking keeps all four");
  check(row[0].id == 1 && near(row[0].score, 0.9f), "highest score first");
  // The 0.9 tie keeps the lower id (1) before 3: stable_sort on the descending
  // comparator preserves insertion order among equal scores.
  check(row[1].id == 3 && near(row[1].score, 0.9f), "tie keeps lower id first");
  check(row[2].id == 2 && near(row[2].score, 0.5f), "middle score third");
  check(row[3].id == 0 && near(row[3].score, 0.2f), "lowest score last");
}

void testRankTrimsToKeep() {
  const std::vector<float> activated{0.2f, 0.9f, 0.5f, 0.9f};
  const auto row = rankClassifyRow(activated, 2);
  check(row.size() == 2, "trimmed to keep");
  check(row[0].id == 1 && row[1].id == 3, "top two survive");
}

void testRankKeepZero() {
  const std::vector<float> activated{0.2f, 0.9f, 0.5f, 0.9f};
  const auto row = rankClassifyRow(activated, 0);
  check(row.empty(), "keep == 0 yields an empty row");
}

void testRankEmptyInput() {
  const std::vector<float> activated;
  check(rankClassifyRow(activated, 4).empty(), "an empty input ranks to an empty row");
}

void testArgmaxTieLowerId() {
  const float a[3] = {0.5f, 0.5f, 0.1f};
  check(argmaxClass(a, 3).value_or(1) == 0, "argmax tie keeps the lower id");
  const float b[3] = {0.1f, 0.5f, 0.5f};
  check(argmaxClass(b, 3).value_or(0) == 1, "argmax tie keeps the lower id (second pair)");
  const float c[3] = {0.1f, 0.2f, 0.9f};
  check(argmaxClass(c, 3).value_or(0) == 2, "argmax picks the highest");
}

void testArgmaxEmpty() {
  // An empty row has no winner: the caller must not promote a default class.
  check(!argmaxClass(nullptr, 0).has_value(), "argmax of an empty row is nullopt");
}

// ---------------------------------------------------------------------------
// NER / POS subword aggregation
// ---------------------------------------------------------------------------

void testAggregateFirstSubword() {
  // First aggregation: the opening subword wins, later rows are ignored.
  std::vector<float> aggregate{0.0f, 0.0f};
  const std::vector<float> first{1.0f, 2.0f};
  accumulateSubword(aggregate, first, NerAggregation::First, 0);
  const std::vector<float> later{9.0f, 8.0f};
  accumulateSubword(aggregate, later, NerAggregation::First, 1);
  check(near(aggregate[0], 1.0f) && near(aggregate[1], 2.0f), "First keeps the opening subword");
}

void testAggregateSimpleSumsThenAverages() {
  std::vector<float> aggregate{0.0f, 0.0f};
  const std::vector<float> row0{1.0f, 2.0f};
  accumulateSubword(aggregate, row0, NerAggregation::Simple, 0);
  const std::vector<float> row1{3.0f, 4.0f};
  accumulateSubword(aggregate, row1, NerAggregation::Simple, 1);
  check(near(aggregate[0], 4.0f) && near(aggregate[1], 6.0f), "Simple sums before closing");
  finishSimpleAggregate(aggregate, NerAggregation::Simple, 2);
  check(near(aggregate[0], 2.0f) && near(aggregate[1], 3.0f), "Simple averages the two subwords");
}

void testAggregateSimpleSingleSubwordUnchanged() {
  std::vector<float> aggregate{1.0f, 2.0f};
  finishSimpleAggregate(aggregate, NerAggregation::Simple, 1);
  check(near(aggregate[0], 1.0f) && near(aggregate[1], 2.0f), "a single subword is not divided");
}

void testAggregateMax() {
  std::vector<float> aggregate{0.0f, 0.0f};
  const std::vector<float> row0{1.0f, 5.0f};
  accumulateSubword(aggregate, row0, NerAggregation::Max, 0);
  const std::vector<float> row1{4.0f, 2.0f};
  accumulateSubword(aggregate, row1, NerAggregation::Max, 1);
  check(near(aggregate[0], 4.0f) && near(aggregate[1], 5.0f), "Max takes per-dimension maxima");
  finishSimpleAggregate(aggregate, NerAggregation::Max, 2);
  check(near(aggregate[0], 4.0f) && near(aggregate[1], 5.0f), "Max is not averaged on close");
}

void testAggregateSameWidth() {
  // The aggregate's own size fixes the class count; a three-dimensional
  // aggregate accumulates three entries of matching width.
  std::vector<float> aggregate{0.0f, 0.0f, 0.0f};
  const std::vector<float> row{2.0f, 5.0f, 7.0f};
  accumulateSubword(aggregate, row, NerAggregation::Simple, 0);
  check(aggregate.size() == 3, "aggregate keeps its three dimensions");
  check(near(aggregate[0], 2.0f) && near(aggregate[1], 5.0f) && near(aggregate[2], 7.0f),
        "opening subword copies every dimension");
  const std::vector<float> row2{1.0f, 1.0f, 1.0f};
  accumulateSubword(aggregate, row2, NerAggregation::Max, 1);
  check(near(aggregate[0], 2.0f) && near(aggregate[1], 5.0f) && near(aggregate[2], 7.0f),
        "Max stays within the aggregate's dimensions");
}

void testAggregateRejectsWidthMismatch() {
  // A three-dimensional aggregate fed a two-dimensional logit row is a tensor
  // width mismatch, not a valid aggregation.
  std::vector<float> aggregate{0.0f, 0.0f, 0.0f};
  const std::vector<float> narrow{1.0f, 2.0f};
  check(throwsInferenceFailed([&] { accumulateSubword(aggregate, narrow, NerAggregation::Simple, 0); }),
        "a width mismatch is rejected as InferenceFailed");
}

// ---------------------------------------------------------------------------
// Encoder similarity batch precondition
// ---------------------------------------------------------------------------

ModelContract contract(bool dynamicBatch, size_t fixedBatch) {
  ModelContract c;
  c.dynamicBatch = dynamicBatch;
  c.fixedBatch = fixedBatch;
  return c;
}

void testSimilarityBatchPrecondition() {
  check(similarityBatchAllowed(contract(true, 0)), "dynamic batch scores two texts");
  check(similarityBatchAllowed(contract(false, 2)), "fixed batch 2 scores two texts");
  check(!similarityBatchAllowed(contract(false, 1)), "fixed batch 1 rejects two texts");
  check(!similarityBatchAllowed(contract(false, 3)), "fixed batch 3 rejects two texts");
}

}  // namespace

int main() {
  testRequireFiniteAcceptsFinite();
  testRequireFiniteRejectsNan();
  testRequireFiniteRejectsInfinity();
  testKeepCount();
  testRankDescendingAndTieOrder();
  testRankTrimsToKeep();
  testRankKeepZero();
  testRankEmptyInput();
  testArgmaxTieLowerId();
  testArgmaxEmpty();
  testAggregateFirstSubword();
  testAggregateSimpleSumsThenAverages();
  testAggregateSimpleSingleSubwordUnchanged();
  testAggregateMax();
  testAggregateSameWidth();
  testAggregateRejectsWidthMismatch();
  testSimilarityBatchPrecondition();

  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("engine_postprocess_test ok\n");
  return 0;
}
