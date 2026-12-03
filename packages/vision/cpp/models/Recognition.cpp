#include "nitro_onnx/models/ocr.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::models {

namespace {

[[noreturn]] void reject(std::string message) {
  throw Error(Error::Code::InvalidArgument, std::move(message));
}

float softmaxMax(const float* row, std::size_t count, std::int32_t& best) {
  float maxValue = -std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(row[i])) {
      reject("recognition output contains a non-finite value");
    }
    if (row[i] > maxValue) {
      maxValue = row[i];
      best = static_cast<std::int32_t>(i);
    }
  }
  float sum = 0.0f;
  for (std::size_t i = 0; i < count; ++i) {
    sum += std::exp(row[i] - maxValue);
  }
  return sum > 0.0f ? 1.0f / sum : 0.0f;
}

}  // namespace

Recognition decodeCtc(const core::TensorView& output, const std::vector<std::string>& charset,
                      const RecognitionOptions& options) {
  std::string why;
  if (!output.validate(why)) {
    reject("recognition output is not a valid tensor: " + why);
  }
  if (output.dtype != core::DType::Float32) {
    reject("recognition output must be float32");
  }
  std::int64_t steps = 0;
  std::int64_t classes = 0;
  if (output.shape.size() == 3 && output.shape[0] == 1) {
    steps = output.shape[1];
    classes = output.shape[2];
  } else if (output.shape.size() == 2) {
    // Some exports drop the batch axis; both layouts carry the same row stride.
    steps = output.shape[0];
    classes = output.shape[1];
  } else {
    reject("recognition output must have shape [1, T, C] or [T, C]");
  }
  if (steps <= 0 || classes <= 0) {
    reject("recognition output has an empty time or class axis");
  }
  if (classes != static_cast<std::int64_t>(charset.size()) + 1) {
    reject("recognition output has " + std::to_string(classes) +
           " classes but the charset has " + std::to_string(charset.size()) +
           " entries plus one blank");
  }
  if (options.blankIndex < 0 || options.blankIndex >= classes) {
    reject("blankIndex is outside the recognition output's class range");
  }

  const float* data = static_cast<const float*>(output.data);
  std::string text;
  double confidenceSum = 0.0;
  std::int32_t kept = 0;
  std::int32_t previous = -1;

  for (std::int64_t t = 0; t < steps; ++t) {
    const float* row = data + t * classes;
    std::int32_t best = -1;
    float bestValue = -std::numeric_limits<float>::infinity();
    for (std::int64_t c = 0; c < classes; ++c) {
      if (!std::isfinite(row[c])) {
        reject("recognition output contains a non-finite value");
      }
      if (row[c] > bestValue) {
        bestValue = row[c];
        best = static_cast<std::int32_t>(c);
      }
    }

    float probability = bestValue;
    if (options.softmax) {
      probability = softmaxMax(row, static_cast<std::size_t>(classes), best);
    }

    const bool repeated = best == previous;
    previous = best;
    if (repeated || best == options.blankIndex) {
      continue;
    }

    const std::int32_t mapped = best > options.blankIndex ? best - 1 : best;
    if (mapped < 0 || mapped >= static_cast<std::int32_t>(charset.size())) {
      reject("recognition output class " + std::to_string(best) +
             " has no charset entry");
    }
    text += charset[static_cast<std::size_t>(mapped)];
    confidenceSum += probability;
    ++kept;
  }

  Recognition result;
  result.text = std::move(text);
  result.score = kept > 0 ? static_cast<float>(confidenceSum / kept) : 0.0f;
  return result;
}

}  // namespace nitro_onnx::models
