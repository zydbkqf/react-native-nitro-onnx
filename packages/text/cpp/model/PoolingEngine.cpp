#include "PoolingEngine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace nitro::onnx::text {

std::vector<float> activate(const float* logits, size_t count, Activation kind) {
  switch (kind) {
    case Activation::None:
      return std::vector<float>(logits, logits + count);
    case Activation::Softmax: {
      if (count == 0) return {};
      // max-subtraction first: a logit of 1000 would otherwise overflow expf.
      const float peak = *std::max_element(logits, logits + count);
      std::vector<float> out(count);
      double sum = 0.0;
      for (size_t i = 0; i < count; ++i) {
        out[i] = std::exp(logits[i] - peak);
        sum += out[i];
      }
      if (!(sum > 0.0)) {
        throw std::runtime_error("softmax normalization underflowed");
      }
      for (float& value : out) value = static_cast<float>(value / sum);
      return out;
    }
    case Activation::Sigmoid: {
      std::vector<float> out(count);
      for (size_t i = 0; i < count; ++i) {
        out[i] = 1.0f / (1.0f + std::exp(-logits[i]));
      }
      return out;
    }
  }
  throw std::runtime_error("unknown activation");
}

std::vector<float> poolSequences(const float* hidden, size_t batchSize, size_t sequenceLength, size_t dimension,
                                 const unsigned char* mask, Pooling kind) {
  std::vector<float> out(batchSize * dimension, 0.0f);
  if (kind == Pooling::Cls) {
    // Position 0 is the start token whenever the tokenizer inserted one.
    for (size_t b = 0; b < batchSize; ++b) {
      const float* row = hidden + (b * sequenceLength) * dimension;
      std::copy(row, row + dimension, out.begin() + static_cast<std::ptrdiff_t>(b * dimension));
    }
    return out;
  }

  constexpr float kNegInf = -std::numeric_limits<float>::infinity();
  for (size_t b = 0; b < batchSize; ++b) {
    float* target = out.data() + b * dimension;
    std::fill(target, target + dimension, kind == Pooling::Max ? kNegInf : 0.0f);
    size_t counted = 0;
    for (size_t s = 0; s < sequenceLength; ++s) {
      if (mask != nullptr && mask[b * sequenceLength + s] == 0) continue;
      ++counted;
      const float* row = hidden + (b * sequenceLength + s) * dimension;
      if (kind == Pooling::Mean) {
        for (size_t d = 0; d < dimension; ++d) target[d] += row[d];
      } else {
        for (size_t d = 0; d < dimension; ++d) target[d] = std::max(target[d], row[d]);
      }
    }
    if (kind == Pooling::Mean) {
      // A fully masked row would divide by zero; the mask always has one
      // non-padding position, but an all-zero mask is treated as "no signal".
      if (counted == 0) {
        std::fill(target, target + dimension, 0.0f);
        continue;
      }
      const float scale = 1.0f / static_cast<float>(counted);
      for (size_t d = 0; d < dimension; ++d) target[d] *= scale;
    } else if (counted == 0) {
      std::fill(target, target + dimension, 0.0f);
    }
  }
  return out;
}

void normalizeL2(float* values, size_t dimension) {
  double sum = 0.0;
  for (size_t i = 0; i < dimension; ++i) sum += static_cast<double>(values[i]) * values[i];
  if (!(sum > 0.0)) return;
  const float scale = static_cast<float>(1.0 / std::sqrt(sum));
  for (size_t i = 0; i < dimension; ++i) values[i] *= scale;
}

float cosineSimilarity(const float* a, const float* b, size_t dimension) {
  double dot = 0.0;
  double normA = 0.0;
  double normB = 0.0;
  for (size_t i = 0; i < dimension; ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    normA += static_cast<double>(a[i]) * a[i];
    normB += static_cast<double>(b[i]) * b[i];
  }
  if (!(normA > 0.0) || !(normB > 0.0)) return 0.0f;
  const double result = dot / std::sqrt(normA * normB);
  // Clamp: rounding can push a perfect match a hair past 1.
  return static_cast<float>(std::max(-1.0, std::min(1.0, result)));
}

}  // namespace nitro::onnx::text
