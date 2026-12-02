#pragma once

#include <cstdint>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

// A detection in the coordinate space of the ImageView handed to the plan, i.e.
// after ImageGeometry::mapBoxToSource() undid the plan's crop and letterbox.
// EXIF orientation is not undone here: the caller may have rotated the pixels
// itself, or handed us a camera frame in the first place.
struct Detection {
  std::int32_t classId = -1;
  float score = 0.0f;
  vision::BoxF box;  // xyxy
};

struct DetectionOptions {
  float scoreThreshold = 0.25f;
  float iouThreshold = 0.45f;
  std::int32_t maxDetections = 300;

  // true when the graph already ran NMS and emits [1, N, 6] rows of
  // (x0, y0, x1, y1, score, classId). Those rows must not be suppressed again:
  // a second pass would drop boxes the model deliberately kept.
  bool endToEnd = false;
};

// YOLO (v8 / v11 family) output decoder.
//
// Raw outputs carry no objectness — the class score is the objectness — and
// arrive in one of two layouts:
//   [1, 4 + classes, anchors]  channel-first (Ultralytics default)
//   [1, anchors, 4 + classes]  candidate-first (transposed exports)
// The channel axis is the smaller one; an output where both axes are equal has
// no defensible interpretation and is rejected rather than guessed at.
//
// Boxes are xywh (centre) in the model's input space, thresholded on the best
// class score, suppressed per class by IoU, mapped back through `geometry`, and
// clipped to the source extent. Results come back best first, at most
// `maxDetections`.
NITRO_ONNX_MODELS_API std::vector<Detection> detectYolo(const core::TensorView& output,
                                                        const vision::ImageGeometry& geometry,
                                                        const DetectionOptions& options = {});

}  // namespace nitro_onnx::models
