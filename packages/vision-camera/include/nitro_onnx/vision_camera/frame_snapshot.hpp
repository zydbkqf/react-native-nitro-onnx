#pragma once

#include <cstdint>
#include <vector>

#include "nitro_onnx/vision/frame_info.hpp"
#include "nitro_onnx/vision/frame_source.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision_camera/export.hpp"

namespace nitro_onnx::vision_camera {

// One analysed frame, copied out of the platform buffer and kept past its
// deadline. Only the pixels the pipeline actually saw: the preview resolution,
// not a sensor still.
//
// Stored as dense NV12 (Y plane, then interleaved UV, no row padding) because
// that is what both encoders want closest: Android's YuvImage speaks NV21 and
// needs a byte swap, iOS builds a 420v pixel buffer directly. Orientation stays
// as metadata so the platform applies it once, in its own image pipeline.
struct FrameSnapshot {
  std::int32_t width = 0;
  std::int32_t height = 0;
  vision::FrameOrientation orientation = vision::FrameOrientation::Up;
  std::uint64_t timestampNs = 0;
  std::uint64_t sequence = 0;
  std::vector<std::uint8_t> nv12;

  bool empty() const { return width <= 0 || height <= 0 || nv12.empty(); }
};

// Copies `view` into `out`, normalising I420 / NV12 / NV21 to NV12. Returns
// false for a format the encoders cannot take (BGRA, Gray8) or a plane whose
// strides describe a region the buffer does not actually hold.
NITRO_ONNX_VISION_CAMERA_API bool captureSnapshot(const vision::ImageView& view,
                                                 const vision::FrameMetadata& metadata,
                                                 FrameSnapshot& out);

}  // namespace nitro_onnx::vision_camera
