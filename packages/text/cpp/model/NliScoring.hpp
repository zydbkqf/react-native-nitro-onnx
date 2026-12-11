#pragma once

#include <cstddef>
#include <optional>
#include <string>

namespace nitro::onnx::text::model {

// P2-gaps §8.3: one NLI row becomes three probabilities, and the caller only
// ever needs entailment and contradiction. Kept separate from the engine so the
// arithmetic can be tested without a model: the two things that go wrong here
// (softmax overflow, and reading a column by position instead of by the name
// the contract resolved) are both invisible in a plausible-looking score.

struct NliProbabilities {
  double entailment = 0.0;
  double neutral = 0.0;
  double contradiction = 0.0;
};

// `columns` are the indices the contract resolved from id2label. `logits` holds
// `classes` floats; anything but three named columns is a contract violation by
// the time it reaches here, so the caller can pass its validated values and let
// this return nullopt only for non-finite input.
std::optional<NliProbabilities> summarizeNliRow(const float* logits, std::size_t classes,
                                                int entailment, int neutral, int contradiction,
                                                std::string* error = nullptr);

}  // namespace nitro::onnx::text::model