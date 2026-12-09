#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/export.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace nitro_onnx::models {

// A detection in the coordinate space of the ImageView handed to the plan, i.e.
// after ImageGeometry::mapBoxToSource() undid the plan's crop and letterbox.
// EXIF orientation is not undone here: the caller may have rotated the pixels
// itself, or handed us a camera frame in the first place.
struct Quad {
  vision::PointF p0;  // top-left
  vision::PointF p1;  // top-right
  vision::PointF p2;  // bottom-right
  vision::PointF p3;  // bottom-left

  vision::PointF& operator[](std::size_t index) {
    return index == 0 ? p0 : index == 1 ? p1 : index == 2 ? p2 : p3;
  }
  const vision::PointF& operator[](std::size_t index) const {
    return index == 0 ? p0 : index == 1 ? p1 : index == 2 ? p2 : p3;
  }
};

struct Keypoint {
  vision::PointF point;
  float score = 0.0f;
  std::string name;
};

struct Detection {
  std::int32_t classId = -1;
  float score = 0.0f;
  vision::BoxF box;  // xyxy
  // Set by the Paddle DB and document decoders, absent for plain YOLO.
  std::optional<Quad> quad;
  // Set by face (6 landmarks) and pose (17 COCO joints) decoders.
  std::optional<std::vector<Keypoint>> keypoints;
};

struct DetectionOptions {
  float scoreThreshold = 0.25f;
  float iouThreshold = 0.45f;
  std::int32_t maxDetections = 300;

  // Class ids to keep, sorted, empty meaning every class. Applied while decoding
  // and not after it: the cap counts surviving detections, so filtering later
  // would let 300 high-scoring boxes of a class nobody asked for consume the
  // slots a lower-scoring requested class needs. An id the model does not emit
  // is simply never matched.
  std::vector<std::int32_t> classes;

  // true when the graph emits final detections as [1, N, 6] rows of
  // (x0, y0, x1, y1, score, classId). Such rows are never suppressed again
  // (a second pass would drop boxes the model deliberately kept), but they are
  // still sorted by score and capped at maxDetections.
  //
  // "Final" is the contract, not "ran NMS internally": NMS-free heads
  // (YOLOv10) and heads that do suppress produce the same shape, and only the
  // latter could be described as having applied a traditional NMS pass.
  bool endToEnd = false;

  // Quarter turns clockwise already applied to the input tensor before the model
  // saw it. The decoder undoes them here, in tensor space, so every box still
  // comes back in the source pixels the caller handed in. Absent on an image
  // that arrived upright, which is the common case.
  std::int32_t tensorQuarters = 0;
};

// YOLO (v8 / v11 family) output decoder.
//
// Raw outputs carry no objectness — the class score is the objectness — and
// arrive in one of two layouts:
//   [1, 4 + classes, anchors]  channel-first (Ultralytics default)
//   [1, anchors, 4 + classes]  candidate-first (transposed exports)
// Layout is detected by taking the smaller axis as the channel axis. That is
// reliable only while anchors outnumber channels (84 vs 8400 at 640 input); a
// 32x32 input would put ~21 anchors against 84 channels and be read backwards.
// Equal axes are rejected rather than guessed at, and callers with unusual input
// sizes should not rely on this heuristic.
//
// Boxes are xywh (centre) in the model's input space, thresholded on the best
// class score, then mapped through `geometry` and clipped to the source extent.
// Degenerate boxes are dropped before suppression: a box that exists only in
// letterbox padding must not suppress a real detection. Suppression runs per
// class on the clipped source boxes, so IoU matches the boxes the caller gets.
// Results come back best first, at most `maxDetections`.
NITRO_ONNX_MODELS_API std::vector<Detection> detectYolo(const core::TensorView& output,
                                                        const vision::ImageGeometry& geometry,
                                                        const DetectionOptions& options = {});

}  // namespace nitro_onnx::models
