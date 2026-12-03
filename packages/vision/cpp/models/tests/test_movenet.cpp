#include <cstdio>
#include <cstdint>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/movenet.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* what) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
  }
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

}  // namespace

int main() {
  using nitro_onnx::models::MoveNetOptions;
  using nitro_onnx::models::detectMoveNet;
  using nitro_onnx::vision::ImageGeometry;

  std::vector<float> output(17 * 3, 0.0f);
  for (int i = 0; i < 17; ++i) {
    output[i * 3] = 20.0f + i;
    output[i * 3 + 1] = 30.0f + i;
    output[i * 3 + 2] = 0.8f;
  }
  const auto result = detectMoveNet(
      viewOf(output, {1, 1, 17, 3}),
      ImageGeometry::fromAffine(64, 64, 64, 64, 1.0f, 1.0f, 0.0f, 0.0f),
      MoveNetOptions{false, 0.2f, 0.3f});
  check(result.size() == 1, "one pose is returned");
  check(result[0].keypoints.has_value() && result[0].keypoints->size() == 17,
        "pose carries seventeen COCO joints");
  check(result[0].keypoints->at(0).name == "nose", "first joint is the nose");
  check(result[0].keypoints->at(0).point.x == 30.0f, "joint x is preserved");
  check(result[0].box.x0 == 30.0f && result[0].box.x1 == 46.0f, "pose box bounds visible joints");

  for (int i = 0; i < 17; ++i) {
    output[i * 3 + 2] = 0.05f;
  }
  const auto rejected = detectMoveNet(
      viewOf(output, {1, 1, 17, 3}),
      ImageGeometry::fromAffine(64, 64, 64, 64, 1.0f, 1.0f, 0.0f, 0.0f),
      MoveNetOptions{false, 0.2f, 0.3f});
  check(rejected.empty(), "low-visibility pose is rejected");

  if (failures == 0) {
    std::printf("movenet tests passed\n");
  }
  return failures == 0 ? 0 : 1;
}
