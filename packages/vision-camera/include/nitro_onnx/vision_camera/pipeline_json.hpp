#pragma once

#include <memory>
#include <string>

#include "nitro_onnx/vision_camera/export.hpp"

namespace margelo::nitro {
class AnyMap;
}

namespace nitro_onnx::vision_camera {

// One structural serialization of a result map, for the leg that crosses a
// platform language instead of C++.
//
// The reason it is JSON and not a field-by-field accessor table: `AnyMap`'s
// value domain is exactly JSON's (null / bool / number / string / array /
// object), so the text form loses nothing, and Kotlin (`org.json`) and Swift
// (`JSONSerialization`) both parse it without a generated converter per key.
// The cost is one string per result — and results are already capped at one slot
// per frame, so it is not on the per-frame path.
NITRO_ONNX_VISION_CAMERA_API std::string pipelineJson(const std::shared_ptr<margelo::nitro::AnyMap>& map);

// The other leg: the installed pipeline arrives from Kotlin/Swift as text, for
// the same reason the result leaves as text. Returns nullptr on malformed input
// (no partial map), so a bad install fails at setPipeline instead of running with
// half a context.
//
// Numbers keep their type: a token without a fraction or an exponent becomes
// int64 when it fits, everything else a double. A context value written as an
// integer therefore still reads back with getInt64().
NITRO_ONNX_VISION_CAMERA_API std::shared_ptr<margelo::nitro::AnyMap> parsePipelineContext(const std::string& json);

}  // namespace nitro_onnx::vision_camera
