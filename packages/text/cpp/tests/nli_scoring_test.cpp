// P2-gaps §8.3: NLI row → three probabilities, tested without a model.
//
// The failure this file exists to prevent is not "softmax is wrong": it is
// "softmax is right but the columns were read by position". An MNLI checkpoint
// orders its head contradiction-first, so a positional read returns a perfectly
// well-formed distribution whose entailment column is really contradiction.

#include <cmath>
#include <cstdio>
#include <string>

#include "model/NliScoring.hpp"

using namespace nitro::onnx::text::model;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

bool near(double a, double b, double epsilon = 1e-9) {
  return std::fabs(a - b) <= epsilon;
}

void testBasicRow() {
  // MNLI order: contradiction, neutral, entailment.
  const float row[3] = {0.0f, 0.0f, 2.0f};
  std::string error;
  const auto p = summarizeNliRow(row, 3, /*entailment=*/2, /*neutral=*/1, /*contradiction=*/0, &error);
  check(p.has_value(), "a plain row is accepted");
  if (!p) {
    std::fprintf(stderr, "  reason: %s\n", error.c_str());
    return;
  }
  check(near(p->entailment + p->neutral + p->contradiction, 1.0), "the three add up to one");
  check(p->entailment > p->neutral && p->entailment > p->contradiction,
        "the largest logit is the largest probability");
  check(p->neutral == p->contradiction, "equal logits stay equal");

  // The same logits with a positional read pick the wrong column: this is the
  // assertion that fails if someone "simplifies" the indices away.
  const auto positional = summarizeNliRow(row, 3, 0, 1, 2, nullptr);
  check(positional.has_value() && !near(positional->entailment, p->entailment),
        "column order changes the result");
}

void testLargeLogits() {
  // log(3) is the softmax threshold: exp(89) already overflows a float.
  const float row[3] = {200.0f, -200.0f, 0.0f};
  const auto p = summarizeNliRow(row, 3, 0, 2, 1, nullptr);
  check(p.has_value(), "large logits do not overflow");
  if (p) {
    check(near(p->entailment, 1.0), "the dominant column takes everything");
    check(p->contradiction >= 0.0 && p->contradiction <= 1.0, "probabilities stay in range");
  }

  const float moderate[3] = {1000.0f, 1000.0f, 1000.0f};
  const auto flat = summarizeNliRow(moderate, 3, 0, 1, 2, nullptr);
  check(flat.has_value() && near(flat->entailment, 1.0 / 3.0, 1e-12),
        "equal large logits stay uniform");
}

void testRejections() {
  const float row[3] = {1.0f, 2.0f, 3.0f};
  check(!summarizeNliRow(nullptr, 3, 0, 1, 2, nullptr).has_value(), "null logits are refused");
  check(!summarizeNliRow(row, 2, 0, 1, 1, nullptr).has_value(), "two columns are refused");
  check(!summarizeNliRow(row, 4, 0, 1, 2, nullptr).has_value(), "four columns are refused");

  // Out-of-range and duplicated indices are both configuration errors that a
  // caller could otherwise turn into a plausible-looking score.
  check(!summarizeNliRow(row, 3, 0, 1, 3, nullptr).has_value(), "an index past the class count");
  check(!summarizeNliRow(row, 3, -1, 1, 2, nullptr).has_value(), "a negative index");
  check(!summarizeNliRow(row, 3, 0, 0, 2, nullptr).has_value(), "the same column twice");

  const float nanRow[3] = {1.0f, std::nanf(""), 3.0f};
  check(!summarizeNliRow(nanRow, 3, 0, 1, 2, nullptr).has_value(), "NaN logits are refused");
  const float infRow[3] = {1.0f, 2.0f, INFINITY};
  check(!summarizeNliRow(infRow, 3, 0, 1, 2, nullptr).has_value(), "infinite logits are refused");
}

void testOrderInvariance() {
  // Permuting (logits, indices) together must not change the outcome: this is
  // the property that makes the named-column contract meaningful.
  const float a[3] = {0.5f, 1.5f, -0.5f};
  const auto forward = summarizeNliRow(a, 3, 1, 0, 2, nullptr);

  // Columns 2,1,0 of `a`, so the names land on new slots: contradiction -> 0,
  // entailment -> 1, neutral -> 2.
  const float permuted[3] = {-0.5f, 1.5f, 0.5f};
  const auto reordered = summarizeNliRow(permuted, 3, /*entailment=*/1, /*neutral=*/2,
                                         /*contradiction=*/0, nullptr);

  check(forward && reordered, "both permutations are accepted");
  if (forward && reordered) {
    check(near(forward->entailment, reordered->entailment), "entailment follows the column, not the slot");
    check(near(forward->neutral, reordered->neutral), "neutral follows the column");
    check(near(forward->contradiction, reordered->contradiction), "contradiction follows the column");
  }
}

}  // namespace

int main() {
  testBasicRow();
  testLargeLogits();
  testRejections();
  testOrderInvariance();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("nli_scoring_test ok\n");
  return 0;
}