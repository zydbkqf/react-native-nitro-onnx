#pragma once

#include <cstdint>
#include <optional>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

struct DocumentQuadOptions {
  // Direct corner exports usually emit coordinates normalized to [0, 1]; some
  // custom heads emit model pixels. The flag is explicit because guessing from
  // the largest value silently accepts a wrong export until the next frame size.
  bool normalized = true;
  // Minimum attached to the returned Detection. A direct quad regressor has no
  // class score, so this makes the result usable without inventing a confidence.
  float score = 1.0f;
};

// Direct four-corner document detector.
//
// Accepted output shapes: [8], [1, 8], [4, 2], [1, 4, 2], [1, 1, 4, 2]. Corners
// are ordered top-left, top-right, bottom-right, bottom-left in model space and
// are mapped through `geometry` into source pixels. The returned Detection has
// classId 0, a quad, and its axis-aligned bounds. A degenerate quad is rejected.
NITRO_ONNX_MODELS_API std::optional<Detection> detectDocumentQuad(
    const core::TensorView& output, const vision::ImageGeometry& geometry,
    const DocumentQuadOptions& options = {});

struct DocumentMaskOptions {
  // Foreground probability threshold on the document mask.
  float threshold = 0.5f;
  // Components smaller than this many model pixels are ignored.
  std::int32_t minSize = 64;
};

// Document boundary from a binary/segmentation mask.
//
// The largest foreground component supplies four extreme boundary points:
// top-left (min x+y), bottom-right (max x+y), top-right (max x-y) and
// bottom-left (min x-y). This handles an axis-aligned or rotated page and,
// unlike a minimum-area rectangle, keeps a trapezoidal perspective page
// trapezoidal. Curved or heavily folded pages need a model that regresses the
// corners directly, because extremes collapse when a fold becomes the boundary.
//
// Accepted mask shapes: [1, 1, H, W] and [1, H, W].
NITRO_ONNX_MODELS_API std::optional<Detection> detectDocumentMask(
    const core::TensorView& output, const vision::ImageGeometry& geometry,
    const DocumentMaskOptions& options = {});

}  // namespace nitro_onnx::models
