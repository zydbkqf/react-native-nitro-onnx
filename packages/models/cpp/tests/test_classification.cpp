#include <cmath>
#include <cstdio>
#include <functional>
#include <cstring>
#include <vector>

#include "nitro_onnx/models/classification.hpp"
#include "nitro_onnx/models/error.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* message) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
  }
}

bool throwsCode(const std::function<void()>& body, nitro_onnx::models::Error::Code expected) {
  try {
    body();
  } catch (const nitro_onnx::models::Error& error) {
    return error.code() == expected;
  }
  return false;
}

nitro_onnx::core::TensorView viewOf(const std::vector<float>& values, std::vector<std::int64_t> shape) {
  nitro_onnx::core::TensorView view;
  view.data = values.data();
  view.bytes = values.size() * sizeof(float);
  view.shape = std::move(shape);
  view.dtype = nitro_onnx::core::DType::Float32;
  return view;
}

}  // namespace

int main() {
  using nitro_onnx::models::classify;
  using nitro_onnx::models::classifyTop;
  using nitro_onnx::models::ClassifyOptions;

  const std::vector<std::string> labels = {"cat", "dog", "bird"};

  // Logits, batched shape: dog wins by a clear margin.
  {
    const std::vector<float> logits = {1.0f, 4.0f, 2.0f};
    const auto view = viewOf(logits, {1, 3});
    const auto top = classifyTop(view, labels);
    check(top.index == 1, "softmax picks the largest logit");
    check(top.score > 0.5f && top.score <= 1.0f, "the score is a probability");
  }

  // The same numbers read as probabilities: still the same winner, score is raw.
  {
    const std::vector<float> probabilities = {0.1f, 0.7f, 0.2f};
    const auto view = viewOf(probabilities, {3});
    ClassifyOptions options;
    options.softmax = false;
    const auto top = classifyTop(view, labels, options);
    check(top.index == 1, "no-softmax mode still picks the largest value");
    check(std::fabs(top.score - 0.7f) < 1e-6f, "no-softmax mode returns the value as-is");
  }

  // Top-3 ordering is score-descending and stable on ties.
  {
    const std::vector<float> scores = {0.2f, 0.2f, 0.6f};
    const auto view = viewOf(scores, {3});
    ClassifyOptions options;
    options.softmax = false;
    options.topK = 3;
    const auto ranked = classify(view, labels, options);
    check(ranked.size() == 3, "topK is honoured");
    check(ranked[0].index == 2, "best first");
    check(ranked[1].index == 0, "ties go to the lower index");
  }

  // Rejections: label count, dtype, shape, non-finite.
  {
    const std::vector<float> scores = {0.1f, 0.2f};
    const auto view = viewOf(scores, {2});
    check(throwsCode([&] { classifyTop(view, labels); }, nitro_onnx::models::Error::Code::InvalidArgument),
          "a label table from another model is rejected");
  }
  {
    const std::vector<float> scores = {1.0f, 2.0f, 3.0f};
    const auto view = viewOf(scores, {3});
    std::vector<std::int64_t> nested = {1, 1, 3};
    auto nestedView = view;
    nestedView.shape = nested;
    check(throwsCode([&] { classifyTop(nestedView, labels); },
                     nitro_onnx::models::Error::Code::UnsupportedOutput),
          "a rank-3 classifier output is rejected");
  }
  {
    const std::vector<float> scores = {1.0f, std::nanf(""), 3.0f};
    const auto view = viewOf(scores, {3});
    check(throwsCode([&] { classifyTop(view, labels); },
                     nitro_onnx::models::Error::Code::InvalidArgument),
          "a non-finite score is rejected");
  }
  {
    std::vector<float> scores = {1.0f, 2.0f, 3.0f};
    auto view = viewOf(scores, {3});
    view.dtype = nitro_onnx::core::DType::Int32;
    view.bytes = scores.size() * sizeof(float);
    check(throwsCode([&] { classifyTop(view, labels); },
                     nitro_onnx::models::Error::Code::UnsupportedOutput),
          "a non-Float32 output is rejected");
  }

  if (failures == 0) {
    std::printf("models classification tests passed\n");
  }
  return failures == 0 ? 0 : 1;
}
