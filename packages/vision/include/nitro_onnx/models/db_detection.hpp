#pragma once

#include <cstdint>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

struct DbDetectionOptions {
  // Probability threshold on the DB map; PaddleOCR's inference default is 0.3.
  float scoreThreshold = 0.3f;
  // PaddleOCR's `unclip_ratio`: expansion after the minimum-area rectangle.
  float unclipRatio = 1.5f;
  // Components smaller than this in model pixels are noise.
  std::int32_t minSize = 3;
  std::int32_t maxDetections = 300;
  // Clockwise quarter turns the caller applied to the tensor before inference,
  // 0..3. The decoder turns the quads back around the map's own size so they
  // land in the frame the host still holds. A map that is not square cannot
  // describe such a turn and is rejected.
  std::int32_t tensorQuarters = 0;
};

// PaddleOCR DB (Differentiable Binarization) output decoder.
//
// Accepts a probability map shaped [1, 1, H, W] or [1, H, W]. Each
// 8-connected component above the threshold becomes one detection; its
// minimum-area rectangle is expanded by `unclipRatio`, mapped back through
// `geometry`, and returned as an ordered quad plus its axis-aligned bounds.
//
// This is not a generic segmentation decoder: a binary mask with no line
// structure would produce one quad per blob, which is exactly what DB is for,
// but an arbitrary semantic-segmentation model is not.
NITRO_ONNX_MODELS_API std::vector<Detection> detectPaddleDb(
    const core::TensorView& output, const vision::ImageGeometry& geometry,
    const DbDetectionOptions& options = {});

}  // namespace nitro_onnx::models
