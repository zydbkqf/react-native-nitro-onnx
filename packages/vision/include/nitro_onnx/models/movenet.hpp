#pragma once

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

struct MoveNetOptions {
  // Coordinates in MoveNet exports are usually normalized to the input tensor;
  // set false for a custom export that already emits input pixels.
  bool normalized = true;
  // A joint below this visibility is ignored when building the person's bounds,
  // but is still returned with its raw score.
  float keypointThreshold = 0.2f;
  // Average visibility below which no person is returned.
  float personThreshold = 0.3f;
};

// MoveNet single-person pose decoder.
//
// Accepts [1, 1, 17, 3] or [1, 17, 3] rows of (y, x, score) in model space.
// Returns at most one Detection whose classId is 0, whose score is the mean
// visibility, whose box bounds the visible joints, and whose keypoints follow
// COCO order.
NITRO_ONNX_MODELS_API std::vector<Detection> detectMoveNet(
    const core::TensorView& output, const vision::ImageGeometry& geometry,
    const MoveNetOptions& options = {});

}  // namespace nitro_onnx::models
