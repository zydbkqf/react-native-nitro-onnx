#include "model/PairBudget.hpp"

#include <algorithm>

namespace nitro::onnx::text::model {

namespace {

PairBudget keepAll(std::size_t referenceTokens, std::size_t answerTokens) {
  PairBudget budget;
  budget.reference = referenceTokens;
  budget.answer = answerTokens;
  return budget;
}

}  // namespace

std::optional<PairBudget> allocateTruncateAnswer(std::size_t referenceTokens,
                                                std::size_t answerTokens,
                                                std::size_t contentBudget) {
  if (referenceTokens <= contentBudget && answerTokens <= contentBudget - referenceTokens) {
    return keepAll(referenceTokens, answerTokens);
  }
  // §8.6: the reference is never cut under this policy. If it does not leave a
  // single token for the answer, the call cannot be made at all.
  if (referenceTokens >= contentBudget) return std::nullopt;

  PairBudget budget;
  budget.reference = referenceTokens;
  budget.answer = contentBudget - referenceTokens;
  budget.referenceTruncated = false;
  budget.answerTruncated = true;
  return budget;
}

std::optional<PairBudget> allocateTruncateLongest(std::size_t referenceTokens,
                                                 std::size_t answerTokens,
                                                 std::size_t contentBudget) {
  // Two content tokens are the floor: with one slot only, one side would enter
  // the model with zero content tokens, and a pair template with an empty side
  // has no defined behaviour.
  if (contentBudget < 2) return std::nullopt;
  if (referenceTokens <= contentBudget && answerTokens <= contentBudget - referenceTokens) {
    return keepAll(referenceTokens, answerTokens);
  }

  const bool protectAnswer = referenceTokens > answerTokens;

  // Every subtraction is guarded: with unsigned counts, `budget - other` on a
  // side that already exceeds the budget wraps to a huge value and silently
  // produces a split larger than the budget. That is not a theoretical case -
  // it is what B < r + a looks like when nobody checked.
  PairBudget budget;
  if (protectAnswer) {
    const std::size_t room = contentBudget > answerTokens ? contentBudget - answerTokens : 0;
    budget.reference = std::min(referenceTokens, std::max<std::size_t>(1, room));
    const std::size_t left = contentBudget > budget.reference ? contentBudget - budget.reference : 0;
    budget.answer = std::min(answerTokens, left);
  } else {
    const std::size_t room = contentBudget > referenceTokens ? contentBudget - referenceTokens : 0;
    budget.answer = std::min(answerTokens, std::max<std::size_t>(1, room));
    const std::size_t left = contentBudget > budget.answer ? contentBudget - budget.answer : 0;
    budget.reference = std::min(referenceTokens, left);
  }
  if (budget.reference < 1 || budget.answer < 1) return std::nullopt;

  budget.referenceTruncated = budget.reference < referenceTokens;
  budget.answerTruncated = budget.answer < answerTokens;
  return budget;
}

std::optional<PairBudget> allocatePair(const PairTruncationPolicy policy,
                                       std::size_t referenceTokens,
                                       std::size_t answerTokens,
                                       std::size_t contentBudget) {
  switch (policy) {
    case PairTruncationPolicy::TruncateAnswer:
      return allocateTruncateAnswer(referenceTokens, answerTokens, contentBudget);
    case PairTruncationPolicy::TruncateLongest:
      return allocateTruncateLongest(referenceTokens, answerTokens, contentBudget);
    case PairTruncationPolicy::Error:
      // Guard the sum the same way the other policies do: adding two unsigned
      // counts can wrap past the budget and bypass this check.
      if (referenceTokens > contentBudget || answerTokens > contentBudget - referenceTokens) {
        return std::nullopt;
      }
      return keepAll(referenceTokens, answerTokens);
  }
  return std::nullopt;
}

PairPlacement placePair(PremiseSide premiseSide, PairDirection direction) {
  // premiseSide names where the *reference* sits in the forward direction.
  // Backward swaps the two texts, so the reference moves to the other slot.
  const bool referenceFirstForward = premiseSide == PremiseSide::First;
  if (direction == PairDirection::Forward) return PairPlacement{referenceFirstForward};
  return PairPlacement{!referenceFirstForward};
}

const char* toString(PairDirection direction) {
  return direction == PairDirection::Forward ? "forward" : "backward";
}

const char* toString(PairTruncationPolicy policy) {
  switch (policy) {
    case PairTruncationPolicy::TruncateAnswer: return "truncate-answer";
    case PairTruncationPolicy::TruncateLongest: return "truncate-longest";
    case PairTruncationPolicy::Error: return "error";
  }
  return "truncate-answer";
}

}  // namespace nitro::onnx::text::model