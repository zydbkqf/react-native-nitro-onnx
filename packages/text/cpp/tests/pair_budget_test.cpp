// P2-gaps §8.6: pair budget allocation, tested without a tokenizer or a model.
// The four boundary cases the design doc names are all here, plus the property
// that matters most: the allocation depends only on the three integers, so the
// forward and backward runs cannot end up cutting different text.

#include <cstdio>
#include <optional>
#include <string>

#include "model/PairBudget.hpp"

using namespace nitro::onnx::text::model;
using nitro::onnx::text::PremiseSide;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

void checkBudget(const std::optional<PairBudget>& budget, std::size_t reference, std::size_t answer,
                 const char* what) {
  if (!budget.has_value()) {
    std::fprintf(stderr, "FAIL %s (expected a budget, got none)\n", what);
    ++g_failures;
  } else if (budget->reference != reference || budget->answer != answer) {
    std::fprintf(stderr, "FAIL %s (expected %zu/%zu, got %zu/%zu)\n", what, reference, answer,
                 budget->reference, budget->answer);
    ++g_failures;
  }
}

void testTruncateAnswer() {
  // Fits: nothing is touched, and neither flag may claim otherwise.
  const auto fits = allocateTruncateAnswer(10, 3, 13);
  checkBudget(fits, 10, 3, "exactly full is not truncation");
  check(fits && !fits->answerTruncated && !fits->referenceTruncated, "both flags stay false");

  // One token over: the answer gives up exactly one token.
  checkBudget(allocateTruncateAnswer(10, 3, 12), 10, 2, "answer loses the overflow");
  const auto cut = allocateTruncateAnswer(10, 3, 12);
  check(cut && cut->answerTruncated && !cut->referenceTruncated, "only the answer is marked");

  // §8.6's hidden boundary: the reference alone fills the window. Reporting
  // this as a budget with answer == 0 would put an empty side into the model.
  check(!allocateTruncateAnswer(10, 3, 10).has_value(), "reference fills the window");
  check(!allocateTruncateAnswer(10, 3, 9).has_value(), "reference overflows the window");

  // The last token of room is still usable.
  checkBudget(allocateTruncateAnswer(10, 3, 11), 10, 1, "one token of room is enough");

  // A reference inside the window is never cut, however lopsided the pair is.
  checkBudget(allocateTruncateAnswer(20, 1, 50), 20, 1, "a long reference is kept whole");

  // A reference past the window is still an error even when the answer is one
  // token: "kept whole" and "does not fit" cannot both be honoured.
  check(!allocateTruncateAnswer(100, 1, 50).has_value(), "an overflowing reference is not cut");
}

void testTruncateLongest() {
  // §8.6's worked example: r=10, a=3, B=12 keeps the answer untouched because
  // the reference is the long side.
  checkBudget(allocateTruncateLongest(10, 3, 12), 9, 3, "the long side yields");

  // Equal sides protect the reference: the answer is cut to 5.
  checkBudget(allocateTruncateLongest(10, 10, 15), 10, 5, "a tie protects the reference");

  // B == 1 cannot give both sides a token.
  check(!allocateTruncateLongest(5, 5, 1).has_value(), "a single token cannot hold a pair");
  check(!allocateTruncateLongest(5, 5, 0).has_value(), "a zero budget is refused");

  // B == 2 with equal sides: one token each, which is the floor that works.
  checkBudget(allocateTruncateLongest(5, 5, 2), 1, 1, "two slots give one token each");

  // Odd difference after truncation: r = a and r + a = B + 1. The extra token
  // goes to the reference, never split by rounding.
  checkBudget(allocateTruncateLongest(5, 5, 9), 5, 4, "an odd remainder lands on the longer side");

  // a = 1 with a reference far past the budget: the answer survives intact.
  checkBudget(allocateTruncateLongest(100, 1, 10), 9, 1, "a one-token answer is kept");

  // The one-token floor also applies when the protected side is the answer.
  const auto floored = allocateTruncateLongest(5, 5, 2);
  check(floored && floored->referenceTruncated && floored->answerTruncated,
        "both sides are marked when both were cut");

  // Fits exactly: no truncation flags.
  const auto untouched = allocateTruncateLongest(4, 4, 8);
  checkBudget(untouched, 4, 4, "an exact fit is not truncation");
  check(untouched && !untouched->referenceTruncated && !untouched->answerTruncated,
        "an exact fit leaves both flags false");
}

void testPolicyDispatch() {
  check(!allocatePair(PairTruncationPolicy::Error, 10, 3, 12).has_value(),
        "error refuses an overflowing pair");
  checkBudget(allocatePair(PairTruncationPolicy::Error, 10, 3, 13), 10, 3, "error passes a fitting pair");

  // The same inputs under two policies give different splits - which is why the
  // policy has to travel in the result.
  checkBudget(allocatePair(PairTruncationPolicy::TruncateAnswer, 10, 3, 12), 10, 2, "answer policy");
  checkBudget(allocatePair(PairTruncationPolicy::TruncateLongest, 10, 3, 12), 9, 3, "longest policy");

  // Purity: same integers, same answer, no hidden state between calls.
  const auto first = allocatePair(PairTruncationPolicy::TruncateLongest, 7, 9, 12);
  const auto second = allocatePair(PairTruncationPolicy::TruncateLongest, 7, 9, 12);
  check(first && second && first->reference == second->reference && first->answer == second->answer,
        "repeated calls agree");
  check(first && first->reference + first->answer <= 12, "the split never exceeds the budget");
}

// §8.6: four combinations, because the rule everyone writes from memory
// ("forward truncates the second slot") is only true for one of them.
void testPlacement() {
  check(placePair(PremiseSide::First, PairDirection::Forward).referenceInFirst,
        "premise first, forward: the reference is in slot one");
  check(!placePair(PremiseSide::First, PairDirection::Backward).referenceInFirst,
        "premise first, backward: the reference moves to slot two");
  check(!placePair(PremiseSide::Second, PairDirection::Forward).referenceInFirst,
        "premise second, forward: the reference is in slot two");
  check(placePair(PremiseSide::Second, PairDirection::Backward).referenceInFirst,
        "premise second, backward: the reference is in slot one");

  // The two directions must never agree about the slot: if they did, the same
  // text would be truncated in both runs and min(f, b) would compare two
  // differently-shaped inputs without saying so.
  for (PremiseSide side : {PremiseSide::First, PremiseSide::Second}) {
    check(placePair(side, PairDirection::Forward).referenceInFirst !=
              placePair(side, PairDirection::Backward).referenceInFirst,
          "the reference never keeps its slot across directions");
  }

  check(std::string(toString(PairDirection::Forward)) == "forward", "direction name");
  check(std::string(toString(PairDirection::Backward)) == "backward", "direction name");
}

void testNames() {
  check(std::string(toString(PairTruncationPolicy::TruncateAnswer)) == "truncate-answer", "policy name");
  check(std::string(toString(PairTruncationPolicy::TruncateLongest)) == "truncate-longest", "policy name");
  check(std::string(toString(PairTruncationPolicy::Error)) == "error", "policy name");
}

}  // namespace

int main() {
  testTruncateAnswer();
  testTruncateLongest();
  testPolicyDispatch();
  testPlacement();
  testNames();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("pair_budget_test ok\n");
  return 0;
}