#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "nitro_onnx/vision_camera/export.hpp"

namespace margelo::nitro {
class AnyMap;
}

namespace nitro_onnx::vision_camera {

// Reserved payload key for the frame context's hot arrays.
//
// Why these two keys and not the whole context: `text` and `detections` are the
// only arrays whose size scales with what the scene contains, and they are the
// only ones a consumer reads element-wise. Everything else (geometry, timings,
// scalars) is small, fixed-size and cheaper to keep in JSON than to describe
// twice.
//
// The payload rides the channel that already exists for tensors (key + rows +
// dims + bytes), so no new bridge method is needed on either platform.
inline constexpr const char* kContextPayloadKey = "__context";

// Bumped whenever the byte layout changes. A consumer that does not know this
// version must ignore the payload rather than read it: the JSON still lists
// `contextBinary.version`, and misreading boxes is worse than dropping them.
inline constexpr std::uint16_t kContextPayloadVersion = 1;

// Context keys that move into the payload. Exported so the JSON writer and the
// encoder prune from the same list instead of two copies drifting apart.
NITRO_ONNX_VISION_CAMERA_API const std::vector<std::string>& contextHotKeys();

// Encodes `text` and `detections` into one flat little-endian buffer:
//
//   magic "NXCB" (4) | version u16 | reserved u16
//   text:       u32 count, then per line  u32 byteLen, bytes,
//                                         f32 score, f32 x0, y0, x1, y1
//   detections: u32 count, then per box   i32 classId, f32 score, f32 x0..y1,
//                                         u8 hasQuad, [f32 x,y * 4],
//                                         u32 keypointCount, [f32 x,y,score * n]
//
// Strings are UTF-8 without a terminator; a reader slices exactly `byteLen`.
// An absent array encodes as count 0, so a consumer never has to distinguish
// "no OCR this frame" from "the key is missing".
NITRO_ONNX_VISION_CAMERA_API std::vector<std::uint8_t> encodeContextPayload(
    const std::shared_ptr<margelo::nitro::AnyMap>& context);

}  // namespace nitro_onnx::vision_camera
