#pragma once

#include <cstdint>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

// One instance mask, cropped to its box. The mask starts at (x0, y0) in the
// image that was handed to the pipeline and has `width * height` bytes; 255 is
// inside the instance, 0 outside.
struct Segmentation {
  std::int32_t classId = -1;
  float score = 0.0f;
  vision::BoxF box;
  std::int32_t width = 0;
  std::int32_t height = 0;
  std::vector<std::uint8_t> mask;
};

struct SegmentationOptions {
  float scoreThreshold = 0.25f;
  float iouThreshold = 0.45f;
  float maskThreshold = 0.5f;
  std::int32_t maxDetections = 100;
  // Per-instance crop is capped so a huge box cannot allocate a full-frame mask
  // per instance. Default 512.
  std::int32_t maxMaskExtent = 512;
};

// YOLOv8-seg decoder.
//
// Predictions are [1, 4 + classes + 32, anchors] or the transposed layout; the
// prototype tensor is [1, 32, h, w] or [1, h, w, 32]. Boxes follow the same
// class-score and NMS rules as YOLO detection. Each kept instance multiplies
// its 32 coefficients with the prototype grid, applies sigmoid, and samples the
// probability map into a cropped uint8 mask in source coordinates.
NITRO_ONNX_MODELS_API std::vector<Segmentation> segmentYolo(
    const core::TensorView& predictions, const core::TensorView& prototypes,
    const vision::ImageGeometry& geometry, const SegmentationOptions& options = {});

}  // namespace nitro_onnx::models
