#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "nitro_onnx/integration/export.hpp"

namespace margelo::nitro {
class AnyMap;
}

namespace nitro_onnx::integration::overlay {

// The four shapes a native overlay knows how to draw. Anything a model produces
// is translated into one of these first, so the overlay renderer never learns
// what a `Detection` or a `TextLine` is.
//
// There is no text shape on purpose: a string is not geometry, and where and how
// big to draw it is a decision the host app owns. Recognised lines arrive as
// rects, and the strings stay in the context for the app to render itself.
enum class Kind : std::uint8_t {
  Rect = 0,
  Polygon = 1,
  Line = 2,
  Point = 3,
};

// One drawable item, in the coordinate space of the frame the model saw
// (source pixels, not view pixels). The view applies one matrix to all of them.
//
// `points` is x,y pairs: a Rect carries 4 floats, a Polygon n*2, a Line 4 and a
// Point 2.
struct Primitive {
  Kind kind = Kind::Rect;
  std::vector<float> points;
  float score = 0.0f;
  std::int32_t classId = -1;
};

// Reads the keys the stages already wrote (`detections`, `text`, `faces`,
// `segments`) and returns what should be drawn. Empty context, empty result.
//
// This is the one place that knows both sides: it is Vision's code and it lives
// in Vision's library, so the Camera package stays task-agnostic while nothing
// has to be serialized twice or written twice by the stage.
//
// A mask is deliberately not a primitive: a per-pixel region cannot be drawn as
// geometry, and pretending it can would produce a bounding box with a different
// meaning. Masks stay in the payload until there is a real mask renderer.
NITRO_ONNX_INTEGRATION_API std::vector<Primitive> describe(
    const std::shared_ptr<margelo::nitro::AnyMap>& context);

}  // namespace nitro_onnx::integration::overlay
