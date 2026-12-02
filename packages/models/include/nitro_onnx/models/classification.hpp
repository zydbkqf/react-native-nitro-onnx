#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/export.hpp"

namespace nitro_onnx::models {

// One label, one score. Deliberately not a "top-k" container: a caller that
// wants five answers calls five times on a ranked list it owns, and the decoder
// stays a pure function of (tensor, labels).
struct Classification {
  std::int32_t index = -1;
  float score = 0.0f;
};

struct ClassifyOptions {
  // Classifier exports disagree: torchvision writes logits, some wrappers bake
  // the softmax into the graph. Treating logits as probabilities gives a
  // plausible-looking answer that is wrong, so this is explicit rather than
  // guessed from the output range.
  bool softmax = true;
  // Rows kept, best first. 1 is "the label", which is what most callers want.
  std::int32_t topK = 1;
};

// Accepts Float32 with shape [N] or [1, N] where N == labels.size(). Returns
// `topK` results sorted by score, best first.
NITRO_ONNX_MODELS_API std::vector<Classification> classify(const core::TensorView& output,
                                                           const std::vector<std::string>& labels,
                                                           const ClassifyOptions& options = {});

// Convenience for the common case: the single best label.
NITRO_ONNX_MODELS_API Classification classifyTop(const core::TensorView& output,
                                                 const std::vector<std::string>& labels,
                                                 const ClassifyOptions& options = {});

}  // namespace nitro_onnx::models
