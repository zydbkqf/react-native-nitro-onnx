#include "nitro_onnx/models/classification.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>

#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::models {

namespace {

void validateAgainstLabels(const core::TensorView& output, const std::vector<std::string>& labels) {
  std::string why;
  if (!output.validate(why)) {
    throw Error(Error::Code::InvalidArgument, "classify: " + why);
  }
  if (output.dtype != core::DType::Float32) {
    throw Error(Error::Code::UnsupportedOutput,
                "classify: only Float32 classifier outputs are decoded");
  }
  const std::vector<std::int64_t>& shape = output.shape;
  const bool flat = shape.size() == 1;
  const bool batched = shape.size() == 2 && shape[0] == 1;
  if (!flat && !batched) {
    throw Error(Error::Code::UnsupportedOutput,
                "classify: expected [N] or [1, N], got rank " + std::to_string(shape.size()));
  }
  const std::int64_t count = flat ? shape[0] : shape[1];
  if (count != static_cast<std::int64_t>(labels.size())) {
    // Both sides in the message: the usual mistake is a labels file from another
    // model, and the count is the only thing that can point at it.
    throw Error(Error::Code::InvalidArgument,
                "classify: output has " + std::to_string(count) + " scores but " +
                    std::to_string(labels.size()) + " labels were given");
  }
  if (labels.empty()) {
    throw Error(Error::Code::InvalidArgument, "classify: the label table is empty");
  }
  if (output.bytes != static_cast<std::size_t>(count) * sizeof(float)) {
    throw Error(Error::Code::InvalidArgument, "classify: byte count disagrees with the shape");
  }
}

std::vector<float> probabilities(const core::TensorView& output, bool softmax) {
  const float* data = static_cast<const float*>(output.data);
  const std::size_t count = static_cast<std::size_t>(output.shape.size() == 1 ? output.shape[0]
                                                                             : output.shape[1]);
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) {
      throw Error(Error::Code::InvalidArgument, "classify: the output carries a non-finite score");
    }
    values[i] = data[i];
  }
  if (!softmax) {
    return values;
  }
  // Max-subtracted: exponentiating raw logits overflows to inf for a confident
  // model, and the shift is exact in float for the difference that matters.
  const float max = *std::max_element(values.begin(), values.end());
  float total = 0.0f;
  for (float& value : values) {
    value = std::exp(value - max);
    total += value;
  }
  if (total == 0.0f || !std::isfinite(total)) {
    throw Error(Error::Code::Internal, "classify: softmax produced a non-finite total");
  }
  for (float& value : values) {
    value /= total;
  }
  return values;
}

}  // namespace

std::vector<Classification> classify(const core::TensorView& output,
                                     const std::vector<std::string>& labels,
                                     const ClassifyOptions& options) {
  validateAgainstLabels(output, labels);
  if (options.topK <= 0) {
    throw Error(Error::Code::InvalidArgument, "classify: topK must be positive");
  }

  const std::vector<float> scores = probabilities(output, options.softmax);
  std::vector<Classification> ranked(scores.size());
  for (std::size_t i = 0; i < scores.size(); ++i) {
    ranked[i].index = static_cast<std::int32_t>(i);
    ranked[i].score = scores[i];
  }

  const std::size_t keep = std::min(static_cast<std::size_t>(options.topK), ranked.size());
  std::partial_sort(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(keep),
                    ranked.end(), [](const Classification& a, const Classification& b) {
                      // Ties go to the lower index so the answer is stable
                      // across runs; argmax on equal scores is a real case with
                      // a dead channel.
                      return a.score > b.score || (a.score == b.score && a.index < b.index);
                    });
  ranked.resize(keep);
  return ranked;
}

Classification classifyTop(const core::TensorView& output, const std::vector<std::string>& labels,
                           const ClassifyOptions& options) {
  ClassifyOptions single = options;
  single.topK = 1;
  return classify(output, labels, single).front();
}

}  // namespace nitro_onnx::models
