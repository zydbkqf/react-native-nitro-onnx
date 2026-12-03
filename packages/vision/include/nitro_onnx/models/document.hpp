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

enum class DocumentMaskActivation {
  // Apply sigmoid only when the tensor looks like logits (a negative value or
  // one above 1.2); a probability map is used as-is.
  Auto,
  None,
  Sigmoid,
};

enum class DocumentMaskRegion {
  // Union of every foreground pixel. DB emits text regions, so their union is
  // the document's content bounds rather than a single text line.
  All,
  // Only the largest 8-connected component, for a page-shaped segmentation.
  Largest,
};

struct DocumentMaskOptions {
  // Foreground probability threshold on the document mask.
  float threshold = 0.5f;
  // Foreground pixels below this count are ignored.
  std::int32_t minSize = 64;
  // DocTR / DB exports logits and needs sigmoid; segmentation heads do not.
  DocumentMaskActivation activation = DocumentMaskActivation::Auto;
  // DB text regions should be merged; a page mask can keep the largest blob.
  DocumentMaskRegion region = DocumentMaskRegion::All;
};

// Document boundary from a binary/segmentation mask.
//
// Foreground pixels supply four extreme points: top-left (min x+y), bottom-right
// (max x+y), top-right (max x-y) and bottom-left (min x-y). This handles an
// axis-aligned or rotated page and, unlike a minimum-area rectangle, keeps a
// trapezoidal perspective page trapezoidal. Curved or heavily folded pages need
// a model that regresses the corners directly, because extremes collapse when a
// fold becomes the boundary.
//
// DocTR / DB detection heads emit text-region logits, not a page mask. Their
// union approximates the content bounds of the page; it does not recover the
// physical paper edge. Accepting `Sigmoid` (or `Auto`) makes those exports work
// without an external sigmoid node.
//
// Accepted mask shapes: [H, W], [1, H, W], [1, 1, H, W] and [1, C, H, W]
// (channel 0 is read).
NITRO_ONNX_MODELS_API std::optional<Detection> detectDocumentMask(
    const core::TensorView& output, const vision::ImageGeometry& geometry,
    const DocumentMaskOptions& options = {});

}  // namespace nitro_onnx::models
