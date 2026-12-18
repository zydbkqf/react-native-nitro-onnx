#include <array>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/blazeface.hpp"

namespace {

using nitro_onnx::models::BlazeFaceOptions;
using nitro_onnx::models::BlazeFaceScoreActivation;
using nitro_onnx::models::detectBlazeFace;
using nitro_onnx::models::blazeFaceAnchorCentersForTesting;
using nitro_onnx::vision::ImageGeometry;

int failures = 0;

void check(bool condition, const char* what) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
  }
}

bool near(float a, float b) {
  return std::fabs(a - b) <= 1e-4f;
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

constexpr std::int32_t kInput = 128;

// 16x16 grid: two anchors per cell, cells row-major over (y, x).
nitro_onnx::vision::PointF expectedGrid16(std::int32_t i) {
  const std::int32_t cell = i / 2;
  const std::int32_t y = cell / 16;
  const std::int32_t x = cell % 16;
  const float step = static_cast<float>(kInput) / 16.0f;
  return {(static_cast<float>(x) + 0.5f) * step, (static_cast<float>(y) + 0.5f) * step};
}

// 8x8 grid: six anchors per cell sharing its centre, row-major over (y, x).
nitro_onnx::vision::PointF expectedGrid8(std::int32_t i) {
  const std::int32_t local = i - 512;
  const std::int32_t y = local / 48;
  const std::int32_t x = (local % 48) / 6;
  const float step = static_cast<float>(kInput) / 8.0f;
  return {(static_cast<float>(x) + 0.5f) * step, (static_cast<float>(y) + 0.5f) * step};
}

void testAnchorLayoutAndOrdering() {
  const auto centers = blazeFaceAnchorCentersForTesting();
  check(centers.size() == 896, "anchor count is 896");

  for (std::int32_t i = 0; i < 512; ++i) {
    const auto want = expectedGrid16(i);
    check(near(centers[i].x, want.x) && near(centers[i].y, want.y),
          "16x16 anchor center matches its cell");
  }
  for (std::int32_t i = 512; i < 896; ++i) {
    const auto want = expectedGrid8(i);
    check(near(centers[i].x, want.x) && near(centers[i].y, want.y),
          "8x8 anchor center matches its cell");
  }

  // Six anchors of the same 8x8 cell share one centre; the first six all sit in
  // cell (0, 0) at (8, 8).
  for (std::int32_t a = 0; a < 6; ++a) {
    check(near(centers[512 + a].x, 8.0f) && near(centers[512 + a].y, 8.0f),
          "eight-by-eight cell anchors share its centre");
  }
  // The last 16x16 cell and the first 8x8 cell are distinct grids.
  check(near(centers[511].x, 124.0f) && near(centers[511].y, 124.0f),
        "last 16x16 anchor is cell (15, 15)");
  check(near(centers[512].x, 8.0f) && near(centers[512].y, 8.0f),
        "first 8x8 anchor is cell (0, 0)");

  // Ordering: within the 8x8 block the centre advances left-to-right, top-down;
  // y must be non-decreasing.
  for (std::int32_t i = 513; i < 896; ++i) {
    check(centers[i].y >= centers[i - 1].y - 1e-4f,
          "8x8 anchors are ordered top-to-bottom");
  }
}

void testDecodeAlignsToAnchor() {
  std::vector<float> regressors(896 * 16, 0.0f);
  std::vector<float> scores(896, 0.0f);

  // Fire anchor 512, the first 8x8 cell at (8, 8). Give it a known box delta and
  // two landmarks so the decoded box/keypoint can be checked against the anchor.
  const std::int32_t anchor = 512;
  float* row = regressors.data() + static_cast<std::size_t>(anchor) * 16;
  row[0] = 2.0f;   // dx: xCenter 8 -> 10
  row[1] = -1.0f;  // dy: yCenter 8 -> 7
  row[2] = 20.0f;  // width
  row[3] = 16.0f;  // height
  row[4] = 1.0f;   // left eye: (9, 10)
  row[5] = 2.0f;
  scores[anchor] = 0.9f;

  const auto result = detectBlazeFace(
      viewOf(regressors, {1, 896, 16}), viewOf(scores, {1, 896, 1}),
      ImageGeometry::fromAffine(128, 128, 128, 128, 1.0f, 1.0f, 0.0f, 0.0f),
      BlazeFaceOptions{0.5f, 0.45f, 100, BlazeFaceScoreActivation::Identity});

  check(result.size() == 1, "one face survives NMS");
  check(result[0].classId == 0, "face class is zero");
  check(near(result[0].score, 0.9f), "probability head score passes through");
  check(near(result[0].box.x0, 0.0f) && near(result[0].box.x1, 20.0f),
        "box x-range follows anchor centre and width");
  check(near(result[0].box.y0, 0.0f) && near(result[0].box.y1, 15.0f),
        "box y-range follows anchor centre and height");

  check(result[0].keypoints.has_value() && result[0].keypoints->size() == 6,
        "face carries six landmarks");
  check(near(result[0].keypoints->at(0).point.x, 9.0f) &&
            near(result[0].keypoints->at(0).point.y, 10.0f),
        "first landmark lands on anchor plus its offset");
  check(near(result[0].keypoints->at(1).point.x, 8.0f) &&
            near(result[0].keypoints->at(1).point.y, 8.0f),
        "unspecified landmark stays at its anchor centre");
  const std::array<const char*, 6> expectedNames = {
      "right_eye", "left_eye", "nose", "mouth", "right_ear", "left_ear"};
  for (int k = 0; k < 6; ++k) {
    check(result[0].keypoints->at(k).name == expectedNames[k],
          "landmark names follow MediaPipe BlazeFace order");
  }
}

// A score of 0.8 sits within 0..1, so the legacy max>1 heuristic reads it as a
// probability. The explicit activation must decide the semantics on its own:
// Sigmoid keeps applying the activation even when every logit stays <= 1.
void testScoreActivationIsExplicit() {
  const float raw = 0.8f;
  const auto build = [&](BlazeFaceScoreActivation activation) {
    std::vector<float> regressors(896 * 16, 0.0f);
    std::vector<float> scores(896, 0.0f);
    float* row = regressors.data() + static_cast<std::size_t>(512) * 16;
    row[0] = 2.0f;
    row[1] = -1.0f;
    row[2] = 20.0f;
    row[3] = 16.0f;
    scores[512] = raw;
    BlazeFaceOptions opts;
    opts.scoreThreshold = 0.5f;
    opts.iouThreshold = 0.45f;
    opts.maxDetections = 100;
    opts.activation = activation;
    return detectBlazeFace(
        viewOf(regressors, {1, 896, 16}), viewOf(scores, {1, 896, 1}),
        ImageGeometry::fromAffine(128, 128, 128, 128, 1.0f, 1.0f, 0.0f, 0.0f), opts);
  };

  const auto identity = build(BlazeFaceScoreActivation::Identity);
  check(identity.size() == 1 && near(identity[0].score, raw),
        "Identity keeps the raw probability");

  const auto sigmoid = build(BlazeFaceScoreActivation::Sigmoid);
  const float expected = 1.0f / (1.0f + std::exp(-raw));
  check(sigmoid.size() == 1 && near(sigmoid[0].score, expected),
        "Sigmoid activates even when all logits stay <= 1");

  const auto legacy = build(BlazeFaceScoreActivation::Auto);
  check(legacy.size() == 1 && near(legacy[0].score, raw),
        "Auto keeps the legacy max>1 heuristic");
}

}  // namespace

int main() {
  testAnchorLayoutAndOrdering();
  testDecodeAlignsToAnchor();
  testScoreActivationIsExplicit();

  // Anchor 0 sits at (4, 4) in the 128-pixel input. A 32-pixel square there and
  // a 0.9 score should produce one clipped face box.
  std::vector<float> regressors(896 * 16, 0.0f);
  std::vector<float> scores(896, 0.0f);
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
      BlazeFaceOptions{0.5f, 0.45f, 100, BlazeFaceScoreActivation::Identity});
  check(result.size() == 1, "one face survives NMS");
  check(result[0].classId == 0, "face class is zero");
  std::printf("face box %.3f %.3f %.3f %.3f\n", result[0].box.x0, result[0].box.y0,
              result[0].box.x1, result[0].box.y1);
  check(result[0].box.x0 == 0.0f && result[0].box.y1 == 20.0f,
        "face box is clipped and mapped to source pixels");
  check(result[0].keypoints.has_value() && result[0].keypoints->size() == 6,
        "face carries six landmarks");
  const std::array<const char*, 6> expectedNames = {
      "right_eye", "left_eye", "nose", "mouth", "right_ear", "left_ear"};
  for (int k = 0; k < 6; ++k) {
    check(result[0].keypoints->at(k).name == expectedNames[k],
          "landmark names follow MediaPipe BlazeFace order");
  }

  if (failures == 0) {
    std::printf("blazeface tests passed\n");
  }
  return failures == 0 ? 0 : 1;
}
