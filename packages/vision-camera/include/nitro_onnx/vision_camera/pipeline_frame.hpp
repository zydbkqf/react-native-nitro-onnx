#pragma once

#include <cstdint>
#include <vector>

#include "nitro_onnx/vision_camera/export.hpp"
#include "nitro_onnx/vision_camera/pipeline_runner.hpp"

namespace nitro_onnx::vision_camera {

// Bumped whenever the layout below changes. A consumer that does not know this
// version must refuse the frame rather than read fields at the wrong offsets:
// misread boxes are worse than missing ones.
inline constexpr std::uint16_t kPipelineFrameVersion = 1;

// One frame's result as a single little-endian blob.
//
// Why one buffer instead of a JSON document plus an array of tensors: a camera
// pipeline publishes 20-30 results per second, and each JSON result cost a
// string build in native code, a UTF-8 decode in JS, and a `JSON.parse` with
// every context key materialised as a JS object. The bytes below carry the same
// information, and a consumer reads only the sections it needs through typed
// views over one `ArrayBuffer`.
//
// Layout, all little-endian:
//
//   "NXRF" | u16 version | u8 status | u8 flags
//   u64 sequence | u64 timestampNs | u64 elapsedNs
//   u32 stageCount | i32 stageIndex | i32 errorCode (-1 when none)
//   u32 imageWidth | u32 imageHeight
//   u16 keyCount | u16 sectionCount
//   keys:     u32 byteLen, bytes ...                     (keyCount entries)
//   sections: u16 keyIndex (0xFFFF = none) | u8 dtype | u8 reserved
//             | u32 rows | u32 dims | u32 offset | u32 length
//   blobs     (offset/length are relative to the blob area, which starts right
//              after the section table. Every blob is padded - inside the blob
//              area - so that `blobStart + offset` is a multiple of 4, which is
//              what a typed array view needs; the offset is that multiple plus
//              whatever padding preceded the blob, not necessarily a multiple of
//              4 itself)
//
// `dtype` tells the reader how to interpret a blob:
//   1 uint8   - tensor bytes, rows x dims
//   2 float32 - tensor values, rows x dims, each float 4 bytes
//   3 context - the `text` / `detections` record stream (see context_binary.hpp)
//   4 overlay - drawable primitives, byte-for-byte in source pixels:
//               u32 count, then per item u8 kind, u8 reserved, i32 classId,
//               f32 score, u16 pointCount, then exactly pointCount f32 scalars
//               (4 for a rect, 8 for a polygon) - pointCount counts floats, not
//               points, which is how both readers consume it
//   5 json    - the context keys that stayed small, as JSON text
//   6 utf8    - an error message
//
// Sections 3, 4 and 5 always exist, even when empty, so a reader can index them
// without a presence check. Overlay geometry is here rather than re-derived in
// Kotlin/Swift: `overlay::describe` knows what a `Detection` is, and duplicating
// that knowledge in two languages is how the boxes drifted the last time.
NITRO_ONNX_VISION_CAMERA_API std::vector<std::uint8_t> pipelineFrameBinary(
    const PipelineOutcome& outcome, std::uint64_t sequence, std::uint64_t timestampNs);

}  // namespace nitro_onnx::vision_camera
