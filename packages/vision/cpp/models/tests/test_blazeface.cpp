#include <cstdio>
#include <cstdint>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/blazeface.hpp"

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
  using nitro_onnx::models::BlazeFaceOptions;
  using nitro_onnx::models::detectBlazeFace;
  using nitro_onnx::vision::ImageGeometry;

  std::vector<float> regressors(896 * 16, 0.0f);
  std::vector<float> scores(896, 0.0f);
  // Anchor 0 sits at (4, 4) in the 128-pixel input. A 32-pixel square there and
  // a 0.9 score should produce one clipped face box.
  regressors[0] = 0.0f;
  regressors[1] = 0.0f;
  regressors[2] = 32.0f;
  regressors[3] = 32.0f;
  for (int keypoint = 0; keypoint < 6; ++keypoint) {
    regressors[4 + keypoint * 2] = 0.0f;
    regressors[5 + keypoint * 2] = 0.0f;
  }
  scores[0] = 0.9f;

  const auto result = detectBlazeFace(
      viewOf(regressors, {1, 896, 16}), viewOf(scores, {1, 896, 1}),
      ImageGeometry::fromAffine(128, 128, 128, 128, 1.0f, 1.0f, 0.0f, 0.0f),
      BlazeFaceOptions{0.5f, 0.45f, 100});
  check(result.size() == 1, "one face survives NMS");
  check(result[0].classId == 0, "face class is zero");
  std::printf("face box %.3f %.3f %.3f %.3f\n", result[0].box.x0, result[0].box.y0,
              result[0].box.x1, result[0].box.y1);
  check(result[0].box.x0 == 0.0f && result[0].box.y1 == 20.0f,
        "face box is clipped and mapped to source pixels");
  check(result[0].keypoints.has_value() && result[0].keypoints->size() == 6,
        "face carries six landmarks");
  check(result[0].keypoints->at(0).name == "left_eye", "landmark names follow BlazeFace order");

  if (failures == 0) {
    std::printf("blazeface tests passed\n");
  }
  return failures == 0 ? 0 : 1;
}
