#pragma once

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

struct BlazeFaceOptions {
  // The 128x128 short-range graph generates 896 anchors; this decoder only
  // accepts that anchor count so a mismatched export is rejected, not shifted.
  float scoreThreshold = 0.5f;
  float iouThreshold = 0.45f;
  std::int32_t maxDetections = 100;
};

// MediaPipe BlazeFace short-range decoder.
//
// Expects two outputs:
//   regressors      [1, N, 16]  (box: x, y, w, h, then six keypoints; scaled by
//                                the 128-pixel input)
//   classificators  [1, N, 1]   (confidence; a head whose maximum exceeds 1 is
//                                treated as raw logits and sigmoid-activated)
// N must be 896. Scores and boxes are mapped through `geometry` into source
// pixels. Keypoints keep BlazeFace's order: left eye, right eye, nose tip,
// mouth centre, left ear lobe, right ear lobe.
NITRO_ONNX_MODELS_API std::vector<Detection> detectBlazeFace(
    const core::TensorView& regressors, const core::TensorView& classificators,
    const vision::ImageGeometry& geometry, const BlazeFaceOptions& options = {});

// Decoder anchor centers in the fixed order the regressor head assumes: the
// 16x16 grid (two anchors per cell) first, then the 8x8 grid (six anchors per
// cell). Exposed only to pin the grid layout and ordering in tests.
NITRO_ONNX_MODELS_API std::vector<vision::PointF> blazeFaceAnchorCentersForTesting();

}  // namespace nitro_onnx::models
