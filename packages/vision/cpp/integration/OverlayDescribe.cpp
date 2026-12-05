#include "nitro_onnx/integration/overlay.hpp"

#if defined(NITRO_ONNX_INTEGRATION_HAVE_ANYMAP)

#include <cmath>
#include <utility>

#include "nitro_onnx/integration/detector_stage.hpp"
#include "nitro_onnx/integration/face_stage.hpp"
#include "nitro_onnx/integration/ocr_stage.hpp"
#include "nitro_onnx/integration/segmenter_stage.hpp"
#include "nitro_onnx/models/face.hpp"
#include "nitro_onnx/models/ocr.hpp"
#include "nitro_onnx/models/segmentation.hpp"

namespace nitro_onnx::integration::overlay {
namespace {

Primitive rectFromBox(const vision::BoxF& box, std::int32_t classId, float score) {
  Primitive primitive;
  primitive.kind = Kind::Rect;
  primitive.points = {box.x0, box.y0, box.x1, box.y1};
  primitive.classId = classId;
  primitive.score = score;
  return primitive;
}

bool boxIsDegenerate(const vision::BoxF& box) {
  return !(box.x1 > box.x0) || !(box.y1 > box.y0);
}

}  // namespace

std::vector<Primitive> describe(const std::shared_ptr<margelo::nitro::AnyMap>& context) {
  std::vector<Primitive> primitives;
  if (context == nullptr) {
    return primitives;
  }

  const auto detections = readDetections(context);
  primitives.reserve(detections.size() + 8);
  for (const auto& detection : detections) {
    if (boxIsDegenerate(detection.box)) {
      continue;
    }
    if (detection.quad.has_value()) {
      // A rotated text/document quad: drawing its box instead would show a
      // rectangle twice the area of the region the decoder actually found.
      Primitive polygon;
      polygon.kind = Kind::Polygon;
      polygon.points = {detection.quad->p0.x, detection.quad->p0.y, detection.quad->p1.x,
                        detection.quad->p1.y, detection.quad->p2.x, detection.quad->p2.y,
                        detection.quad->p3.x, detection.quad->p3.y};
      polygon.classId = detection.classId;
      polygon.score = detection.score;
      primitives.push_back(std::move(polygon));
      continue;
    }
    primitives.push_back(rectFromBox(detection.box, detection.classId, detection.score));
  }

  const auto lines = readTextLines(context);
  for (const auto& line : lines) {
    if (boxIsDegenerate(line.box)) {
      continue;
    }
    primitives.push_back(rectFromBox(line.box, -1, line.score));
    Primitive text;
    text.kind = Kind::Text;
    text.points = {line.box.x0, line.box.y0};
    text.text = line.text;
    text.score = line.score;
    // A line recognised upside down is rotated 180 by the classifier, so the
    // renderer needs that to not draw it mirrored on screen.
    text.rotation = line.rotation == 0 ? 0.0f : 180.0f;
    primitives.push_back(std::move(text));
  }

  const auto faces = readFaces(context);
  for (const auto& face : faces) {
    if (boxIsDegenerate(face.box)) {
      continue;
    }
    primitives.push_back(rectFromBox(face.box, face.classId, face.score));
  }

  // Segments are drawn as their boxes: the mask is a per-pixel region and lives
  // in the payload. A box here is a label, not a claim about the shape inside.
  const auto segments = readSegments(context);
  for (const auto& segment : segments) {
    if (boxIsDegenerate(segment.box)) {
      continue;
    }
    primitives.push_back(rectFromBox(segment.box, segment.classId, segment.score));
  }

  return primitives;
}

}  // namespace nitro_onnx::integration::overlay

#endif  // NITRO_ONNX_INTEGRATION_HAVE_ANYMAP
