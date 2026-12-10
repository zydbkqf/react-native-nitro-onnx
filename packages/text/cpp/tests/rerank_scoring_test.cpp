#include <cmath>
#include <cstdio>
#include <vector>

#include "model/RerankScoring.hpp"

using nitro::onnx::text::RankedDocumentScore;
using nitro::onnx::text::ScoreMode;
using nitro::onnx::text::combineScore;
using nitro::onnx::text::sortAndTruncate;

namespace {

int g_failures = 0;

void check(bool condition, const char* what) {
  if (!condition) {
    std::printf("  FAIL %s\n", what);
    ++g_failures;
  }
}

void expect(bool condition, const char* what) {
  std::printf("  %s %s\n", condition ? "ok  " : "FAIL", what);
  check(condition, what);
}

void testScoreModes() {
  float one[1] = {0.0f};
  expect(combineScore(one, 1, ScoreMode::Logit) == 0.0, "logit passes the raw value");
  expect(std::abs(combineScore(one, 1, ScoreMode::Sigmoid) - 0.5) < 1e-12, "sigmoid(0) == 0.5");

  float hot[1] = {800.0f};
  float cold[1] = {-800.0f};
  expect(combineScore(hot, 1, ScoreMode::Sigmoid) == 1.0, "sigmoid saturates high without inf");
  expect(combineScore(cold, 1, ScoreMode::Sigmoid) == 0.0, "sigmoid saturates low without inf/NaN");

  float two[2] = {0.0f, 0.0f};
  expect(std::abs(combineScore(two, 2, ScoreMode::Softmax1) - 0.5) < 1e-12, "softmax1 at tie == 0.5");
  float lopsided[2] = {0.0f, 50.0f};
  expect(std::abs(combineScore(lopsided, 2, ScoreMode::Softmax1) - 1.0) < 1e-9,
         "softmax1 of a dominant label 1 == 1");
  float reversed[2] = {50.0f, 0.0f};
  expect(combineScore(reversed, 2, ScoreMode::Softmax1) < 1e-9, "softmax1 of a dominant label 0 == 0");

  // Width and mode must agree: the mismatch has to surface as NaN, because the
  // engine turns it into MODEL_CONTRACT_MISMATCH instead of inventing a score.
  expect(std::isnan(combineScore(two, 2, ScoreMode::Logit)), "logit with C == 2 is a mismatch");
  expect(std::isnan(combineScore(two, 2, ScoreMode::Sigmoid)), "sigmoid with C == 2 is a mismatch");
  expect(std::isnan(combineScore(one, 1, ScoreMode::Softmax1)), "softmax1 with C == 1 is a mismatch");
}

void testOrdering() {
  std::vector<RankedDocumentScore> ranked{{2, 0.4}, {0, 0.9}, {1, 0.4}, {3, 0.9}};
  sortAndTruncate(ranked, ranked.size());
  expect(ranked[0].index == 0 && ranked[1].index == 3, "descending score, ties by lower index");
  expect(ranked[2].index == 1 && ranked[3].index == 2, "0.4 tail keeps index order");

  // A chunked run appends in index order, so the sort must be the only thing
  // that decides positions — never insertion order.
  std::vector<RankedDocumentScore> chunked{{0, 0.1}, {1, 0.9}, {2, 0.1}, {3, 0.9}, {4, 0.5}};
  sortAndTruncate(chunked, 3);
  expect(chunked.size() == 3, "topK truncates to exactly K");
  expect(chunked[0].index == 1 && chunked[1].index == 3, "first two are the 0.9 pair");
  expect(chunked[2].index == 4, "third is the 0.5 document");

  std::vector<RankedDocumentScore> zero{{5, 0.2}};
  sortAndTruncate(zero, 0);
  expect(zero.empty(), "topK == 0 keeps nothing");
}

}  // namespace

int main() {
  testScoreModes();
  testOrdering();
  if (g_failures == 0) {
    std::printf("SUMMARY failed=0\n");
    return 0;
  }
  std::printf("SUMMARY failed=%d\n", g_failures);
  return 1;
}
