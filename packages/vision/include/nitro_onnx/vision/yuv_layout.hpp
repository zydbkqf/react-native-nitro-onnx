#pragma once

#include <cstddef>
#include <cstdint>

#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"

namespace nitro_onnx::vision {

// One platform plane exactly as the OS reports it. Three of these describe an
// Android YUV_420_888 frame; the same struct also fits a CVPixelBuffer or a
// decoded I420 buffer, so the mapping rules are testable without a device.
struct YuvPlaneDesc {
  const std::uint8_t* data = nullptr;
  std::size_t size = 0;        // bytes the platform says are readable
  std::size_t rowStride = 0;   // bytes between adjacent row starts
  std::size_t pixelStride = 0; // bytes between horizontally adjacent samples
};

enum class YuvLayout : std::uint8_t {
  Unsupported = 0,  // not expressible as a view; the caller must copy
  I420,
  NV12,  // interleaved U,V starting at U
  NV21,  // interleaved V,U starting at V
};

struct YuvMapping {
  YuvLayout layout = YuvLayout::Unsupported;
  ImageView view{};  // meaningful only when layout != Unsupported
};

// Maps a YUV_420_888 triple to a format the engine reads without copying.
//
// The NV decision is made from the *address difference between the two chroma
// planes*, never from capacity, position/limit, or a device model list: only the
// address tells which channel sits in the even byte. Both orders are accepted,
// because Android HALs ship both (measured: V-first on the reference device).
//
// Returns Unsupported for anything that cannot be described without lying about
// strides or sizes; the caller then takes the copy fallback. Never allocates,
// never throws.
NITRO_ONNX_VISION_API YuvMapping mapYuv420(std::int32_t width, std::int32_t height,
                                           const YuvPlaneDesc planes[3]) noexcept;

NITRO_ONNX_VISION_API const char* toString(YuvLayout layout) noexcept;

}  // namespace nitro_onnx::vision
