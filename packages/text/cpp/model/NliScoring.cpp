#include "model/NliScoring.hpp"

#include <cmath>
#include <limits>

namespace nitro::onnx::text::model {

namespace {

bool inRange(int index, std::size_t classes) {
  return index >= 0 && static_cast<std::size_t>(index) < classes;
}

}  // namespace

std::optional<NliProbabilities> summarizeNliRow(const float* logits, std::size_t classes,
                                                int entailment, int neutral, int contradiction,
                                                std::string* error) {
  const auto fail = [](const char* message, std::string* sink) -> std::optional<NliProbabilities> {
    if (sink != nullptr) *sink = message;
    return std::nullopt;
  };

  if (logits == nullptr) return fail("logits are null", error);
  if (classes != 3) return fail("nli needs exactly three columns", error);
  if (!inRange(entailment, classes) || !inRange(neutral, classes) || !inRange(contradiction, classes)) {
    // Duplicate columns would let one probability be counted twice and the three
    // would no longer sum to one; the contract rejects duplicates earlier.
    return fail("nli columns must be three distinct indices", error);
  }
  if (entailment == neutral || entailment == contradiction || neutral == contradiction) {
    return fail("nli columns must be three distinct indices", error);
  }

  // Softmax without the max subtraction overflows to inf for logits around 90,
  // and inf/inf is NaN - a silently meaningless score. Subtracting the maximum
  // is exact in the sense that it cannot change the ratios.
  float peak = logits[0];
  for (std::size_t i = 1; i < classes; ++i) {
    if (logits[i] > peak) peak = logits[i];
  }
  if (!std::isfinite(peak)) return fail("logits are not finite", error);

  double sum = 0.0;
  double exps[3] = {0.0, 0.0, 0.0};
  for (std::size_t i = 0; i < classes; ++i) {
    if (!std::isfinite(logits[i])) return fail("logits are not finite", error);
    exps[i] = std::exp(static_cast<double>(logits[i] - peak));
    sum += exps[i];
  }
  if (!(sum > 0.0) || !std::isfinite(sum)) return fail("softmax denominator is degenerate", error);

  NliProbabilities probabilities;
  probabilities.entailment = exps[static_cast<std::size_t>(entailment)] / sum;
  probabilities.neutral = exps[static_cast<std::size_t>(neutral)] / sum;
  probabilities.contradiction = exps[static_cast<std::size_t>(contradiction)] / sum;
  return probabilities;
}

}  // namespace nitro::onnx::text::model