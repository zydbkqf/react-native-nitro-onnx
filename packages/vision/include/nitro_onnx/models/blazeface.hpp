#pragma once

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

enum class BlazeFaceScoreActivation {
  // The classificator head emits raw logits; apply sigmoid. The verified
  // MediaPipe short-range export emits logits, so this is the default.
  Sigmoid,
  // The head already emits probabilities; use the scores as-is.
  Identity,
  // Legacy heuristic: sigmoid when the head's maximum exceeds 1, otherwise the
  // raw score. Ambiguous for logits that stay within 0..1; prefer Sigmoid or
  // Identity once the export format is known.
  Auto,
};

struct BlazeFaceOptions {
  // The 128x128 short-range graph generates 896 anchors; this decoder only
  // accepts that anchor count so a mismatched export is rejected, not shifted.
  float scoreThreshold = 0.5f;
  float iouThreshold = 0.45f;
  std::int32_t maxDetections = 100;
  BlazeFaceScoreActivation activation = BlazeFaceScoreActivation::Sigmoid;
};

// MediaPipe BlazeFace short-range decoder.
//
// Expects two outputs:
//   regressors      [1, N, 16]  (box: x, y, w, h, then six keypoints; scaled by
//                                the 128-pixel input)
//   classificators  [1, N, 1]   (confidence; interpreted per `activation`)
// N must be 896. Scores and boxes are mapped through `geometry` into source
// pixels. Keypoints keep MediaPipe's order (subject's perspective): right eye,
// left eye, nose tip, mouth centre, right ear tragion, left ear tragion.
NITRO_ONNX_MODELS_API std::vector<Detection> detectBlazeFace(
    const core::TensorView& regressors, const core::TensorView& classificators,
    const vision::ImageGeometry& geometry, const BlazeFaceOptions& options = {});

// Decoder anchor centers in the fixed order the regressor head assumes: the
// 16x16 grid (two anchors per cell) first, then the 8x8 grid (six anchors per
// cell). Exposed only to pin the grid layout and ordering in tests.
NITRO_ONNX_MODELS_API std::vector<vision::PointF> blazeFaceAnchorCentersForTesting();

}  // namespace nitro_onnx::models
