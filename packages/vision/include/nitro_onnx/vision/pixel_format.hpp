#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "nitro_onnx/vision/export.hpp"

namespace nitro_onnx::vision {

// P1 caps the plane count at 3 (I420). A view is a fixed-size value type on
// purpose: it is built and passed on every call, so it must not allocate.
inline constexpr std::uint8_t kMaxPlanes = 3;

// P1 covers byte-aligned, non-bit-packed formats only. RGB565 is deliberately
// absent: the zero-copy mobile sources are iOS 32BGRA and Android YUV_420_888,
// and neither produces it.
enum class PixelFormat : std::uint8_t {
  Unknown = 0,
  Gray8,     // 1 plane, 1 component
  RGB888,    // 1 plane, 3 components, interleaved
  BGR888,    // same storage layout, different channel order
  RGBA8888,  // 1 plane, 4 components, interleaved
  BGRA8888,  // same storage layout, different channel order
  I420,      // 3 planes: Y 1x, U 2x2, V 2x2
  NV12,      // 2 planes: Y 1x, interleaved UV at 2x2
  NV21,      // 2 planes: Y 1x, interleaved VU at 2x2
};

// Per-plane sampling structure. bytesPerSample is derived as
// components * bytesPerComponent and holds for every P1 format, which is why
// there is no separate "packed" flag: bit packing would be a different
// concept and is not supported.
struct PlaneFormatInfo {
  std::uint8_t subsampleX = 1;          // 1 or 2
  std::uint8_t subsampleY = 1;          // 1 or 2
  std::uint8_t components = 1;          // components per sample on this plane
  std::uint8_t bytesPerComponent = 1;
};

struct PixelFormatInfo {
  std::uint8_t planeCount = 0;  // 0 means Unknown / unsupported
  std::uint8_t channels = 0;    // logical channel count, NV12 is 3
  std::array<PlaneFormatInfo, kMaxPlanes> planes{};
};

NITRO_ONNX_VISION_API PixelFormatInfo describe(PixelFormat format) noexcept;

NITRO_ONNX_VISION_API bool isSupported(PixelFormat format) noexcept;

NITRO_ONNX_VISION_API std::size_t bytesPerSample(const PlaneFormatInfo& plane) noexcept;

NITRO_ONNX_VISION_API bool isSubsampled(const PixelFormatInfo& info) noexcept;

// Storage extent of one plane for a logical image of width x height.
// Rounds up, so 1081x777 YUV420 yields 541x389 chroma. Returns false for an
// out-of-range plane index or a non-positive extent. Dimensions are never
// derived from the format alone: cropped and platform-specific plane layouts
// differ, so ImagePlane::width/height stay authoritative.
NITRO_ONNX_VISION_API bool planeExtent(const PixelFormatInfo& info, std::int32_t width,
                                       std::int32_t height, std::uint8_t plane,
                                       std::int32_t* outWidth,
                                       std::int32_t* outHeight) noexcept;

NITRO_ONNX_VISION_API const char* toString(PixelFormat format) noexcept;

}  // namespace nitro_onnx::vision
