#pragma once

#include <cstddef>
#include <vector>

#include "ModelContract.hpp"

namespace nitro::onnx::text {

// Numeric half of the model tasks: pooling, activation and similarity.
// Deliberately free of ONNX Runtime and NitroModules so the contracts of
// design §6.5 are unit-testable.

// Elementwise activation over one row of logits.
std::vector<float> activate(const float* logits, size_t count, Activation kind);

// Sentence pooling over `[batch, sequence, dimension]`; `mask` excludes padding
// for mean / max, and `kind` must not be Pooling::None.
std::vector<float> poolSequences(const float* hidden, size_t batchSize, size_t sequenceLength, size_t dimension,
                                 const unsigned char* mask, Pooling kind);

// L2 normalisation in place; a zero vector stays zeros instead of turning into NaNs.
void normalizeL2(float* values, size_t dimension);

// Cosine similarity of two equally sized vectors; 0 when either side is zero.
float cosineSimilarity(const float* a, const float* b, size_t dimension);

}  // namespace nitro::onnx::text
