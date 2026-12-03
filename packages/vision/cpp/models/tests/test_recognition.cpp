#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "nitro_onnx/models/error.hpp"
#include "nitro_onnx/models/ocr.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* message) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
  }
}

bool near(float a, float b, float tolerance = 1e-4f) { return std::fabs(a - b) <= tolerance; }

bool throwsCode(const std::function<void()>& body, nitro_onnx::models::Error::Code expected) {
  try {
    body();
  } catch (const nitro_onnx::models::Error& error) {
    return error.code() == expected;
  }
  return false;
}

nitro_onnx::core::TensorView viewOf(const std::vector<float>& values,
                                    std::vector<std::int64_t> shape) {
  nitro_onnx::core::TensorView view;
  view.data = values.data();
  view.bytes = values.size() * sizeof(float);
  view.shape = std::move(shape);
  view.dtype = nitro_onnx::core::DType::Float32;
  return view;
}

// One class index per time step. The selected class gets 0.9 and the rest split
// 0.1, so a kept step contributes exactly 0.9 to the mean confidence.
std::vector<float> rowsOf(const std::vector<int>& classes, int classCount) {
  std::vector<float> data;
  for (int selected : classes) {
    for (int c = 0; c < classCount; ++c) {
      data.push_back(c == selected ? 0.9f : 0.1f / static_cast<float>(classCount - 1));
    }
  }
  return data;
}

}  // namespace

int main() {
  using nitro_onnx::models::RecognitionOptions;
  using nitro_onnx::models::decodeCtc;

  const std::vector<std::string> charset = {"a", "b", "c", "d"};

  {
    // a a blank b -> "ab": the repeat collapses, the blank separates the two
    // characters, and the trailing line is emptied by the blank.
    const std::vector<float> data = rowsOf({1, 1, 0, 2}, 5);
    const auto result = decodeCtc(viewOf(data, {1, 4, 5}), charset);
    check(result.text == "ab", "greedy collapse and blank removal");
    check(near(result.score, 0.9f), "mean confidence over kept steps");
  }

  {
    // a a blank a -> "aa": a repeat is collapsed before blanks are dropped, so
    // the character after the blank is kept rather than folded into the first.
    const std::vector<float> data = rowsOf({1, 1, 0, 1}, 5);
    const auto result = decodeCtc(viewOf(data, {1, 4, 5}), charset);
    check(result.text == "aa", "blank between repeats keeps both characters");
  }

  {
    // Same rows without the batch axis.
    const std::vector<float> data = rowsOf({1, 0, 2}, 5);
    const auto result = decodeCtc(viewOf(data, {3, 5}), charset);
    check(result.text == "ab", "two-dimensional output");
  }

  {
    // Blank in the middle: class 1 maps to "b", class 3 maps to "c".
    const std::vector<float> data = rowsOf({1, 2, 3}, 5);
    RecognitionOptions options;
    options.blankIndex = 2;
    const auto result = decodeCtc(viewOf(data, {1, 3, 5}), charset, options);
    check(result.text == "bc", "blank index is removed by index, not position");
  }

  {
    const std::vector<float> data = rowsOf({1, 2}, 5);
    check(throwsCode([&] { decodeCtc(viewOf(data, {1, 2, 5}), {"a", "b", "c"}); },
                     nitro_onnx::models::Error::Code::InvalidArgument),
          "class count must equal charset.size() + 1");
  }

  {
    std::vector<float> data = rowsOf({1, 2}, 5);
    data[0] = std::numeric_limits<float>::quiet_NaN();
    check(throwsCode([&] { decodeCtc(viewOf(data, {1, 2, 5}), charset); },
                     nitro_onnx::models::Error::Code::InvalidArgument),
          "non-finite output is rejected");
  }

  {
    // Softmax only changes the reported confidence; the argmax path is the same.
    const std::vector<float> data = {0.0f, 2.0f, 0.0f, 0.0f, 0.0f};
    RecognitionOptions options;
    options.softmax = true;
    const auto result = decodeCtc(viewOf(data, {1, 1, 5}), charset, options);
    check(result.text == "a", "softmax argmax");
    check(near(result.score, 0.6488f, 1e-3f), "softmax confidence");
  }

  if (failures == 0) {
    std::printf("recognition tests passed\n");
  }
  return failures == 0 ? 0 : 1;
}
