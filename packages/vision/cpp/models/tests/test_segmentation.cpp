#include <cstdio>
#include <cstdint>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/segmentation.hpp"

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
  using nitro_onnx::models::SegmentationOptions;
  using nitro_onnx::models::segmentYolo;
  using nitro_onnx::vision::ImageGeometry;

  // One class, 32 coefficients -> 37 channels, two anchors.
  std::vector<float> predictions(38 * 2, 0.0f);
  predictions[4 * 2 + 0] = 0.9f;
  predictions[0 * 2 + 0] = 10.0f;
  predictions[1 * 2 + 0] = 10.0f;
  predictions[2 * 2 + 0] = 20.0f;
  predictions[3 * 2 + 0] = 20.0f;
  std::vector<float> prototypes(32, 1.0f);

  const auto result = segmentYolo(
      viewOf(predictions, {1, 38, 2}), viewOf(prototypes, {1, 32, 1, 1}),
      ImageGeometry::fromAffine(64, 64, 64, 64, 1.0f, 1.0f, 0.0f, 0.0f),
      SegmentationOptions{0.25f, 0.45f, 0.4f, 100, 512});
  check(result.size() == 1, "one mask is returned");
  check(result[0].classId == 0 && result[0].score > 0.8f, "mask keeps class and score");
  check(result[0].box.x0 == 0.0f && result[0].box.y1 == 20.0f,
        "mask box is the clipped source box");
  check(result[0].width == 20 && result[0].height == 20, "mask is cropped to the box extent");
  check(result[0].mask.size() == 400 && result[0].mask[0] == 255,
        "zero coefficients plus positive prototypes fill the mask");

  predictions[4 * 2] = 0.1f;
  const auto empty = segmentYolo(
      viewOf(predictions, {1, 38, 2}), viewOf(prototypes, {1, 32, 1, 1}),
      ImageGeometry::fromAffine(64, 64, 64, 64, 1.0f, 1.0f, 0.0f, 0.0f),
      SegmentationOptions{0.25f, 0.45f, 0.4f, 100, 512});
  check(empty.empty(), "low score is rejected");

  // Both axes exceed 37: the smaller axis is channels (116), not anchors (1000).
  std::vector<float> wide(116 * 1000, 0.0f);
  wide[4 * 1000 + 0] = 0.9f;
  wide[0 * 1000 + 0] = 10.0f;
  wide[1 * 1000 + 0] = 10.0f;
  wide[2 * 1000 + 0] = 20.0f;
  wide[3 * 1000 + 0] = 20.0f;
  const auto wideResult = segmentYolo(
      viewOf(wide, {1, 116, 1000}), viewOf(prototypes, {1, 32, 1, 1}),
      ImageGeometry::fromAffine(64, 64, 64, 64, 1.0f, 1.0f, 0.0f, 0.0f),
      SegmentationOptions{0.25f, 0.45f, 0.4f, 100, 512});
  check(wideResult.size() == 1 && wideResult[0].classId == 0,
        "both-large prediction axes use the smaller axis as channels");

  if (failures == 0) {
    std::printf("segmentation tests passed\n");
  }
  return failures == 0 ? 0 : 1;
}
