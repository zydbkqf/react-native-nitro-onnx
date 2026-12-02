#include "nitro_onnx/vision/pixel_format.hpp"

#include "nitro_onnx/vision/image_view.hpp"

namespace nitro_onnx::vision {
namespace {

// Positive inputs only, and never (value + divisor - 1) / divisor: that form
// overflows int32 at width = INT32_MAX.
constexpr std::int32_t ceilDiv(std::int32_t value, std::int32_t divisor) noexcept {
  return value / divisor + (value % divisor != 0 ? 1 : 0);
}

}  // namespace

PixelFormatInfo describe(PixelFormat format) noexcept {
  PixelFormatInfo info{};
  switch (format) {
    case PixelFormat::Gray8:
      info.planeCount = 1;
      info.channels = 1;
      info.planes[0] = {1, 1, 1, 1};
      break;
    case PixelFormat::RGB888:
    case PixelFormat::BGR888:
      info.planeCount = 1;
      info.channels = 3;
      info.planes[0] = {1, 1, 3, 1};
      break;
    case PixelFormat::RGBA8888:
    case PixelFormat::BGRA8888:
      info.planeCount = 1;
      info.channels = 4;
      info.planes[0] = {1, 1, 4, 1};
      break;
    case PixelFormat::I420:
      info.planeCount = 3;
      info.channels = 3;
      info.planes[0] = {1, 1, 1, 1};
      info.planes[1] = {2, 2, 1, 1};
      info.planes[2] = {2, 2, 1, 1};
      break;
    case PixelFormat::NV12:
    case PixelFormat::NV21:
      info.planeCount = 2;
      info.channels = 3;
      info.planes[0] = {1, 1, 1, 1};
      info.planes[1] = {2, 2, 2, 1};
      break;
    case PixelFormat::Unknown:
      break;
  }
  return info;
}

bool isSupported(PixelFormat format) noexcept { return describe(format).planeCount != 0; }

std::size_t bytesPerSample(const PlaneFormatInfo& plane) noexcept {
  return static_cast<std::size_t>(plane.components) * plane.bytesPerComponent;
}

bool isSubsampled(const PixelFormatInfo& info) noexcept {
  for (std::uint8_t i = 0; i < info.planeCount; ++i) {
    if (info.planes[i].subsampleX > 1 || info.planes[i].subsampleY > 1) {
      return true;
    }
  }
  return false;
}

bool planeExtent(const PixelFormatInfo& info, std::int32_t width, std::int32_t height,
                 std::uint8_t plane, std::int32_t* outWidth, std::int32_t* outHeight) noexcept {
  if (outWidth == nullptr || outHeight == nullptr) {
    return false;
  }
  if (info.planeCount == 0 || plane >= info.planeCount) {
    return false;
  }
  if (width <= 0 || height <= 0) {
    return false;
  }
  const PlaneFormatInfo& layout = info.planes[plane];
  if (layout.subsampleX == 0 || layout.subsampleY == 0) {
    return false;
  }
  *outWidth = ceilDiv(width, layout.subsampleX);
  *outHeight = ceilDiv(height, layout.subsampleY);
  return true;
}

const char* toString(PixelFormat format) noexcept {
  switch (format) {
    case PixelFormat::Gray8:
      return "Gray8";
    case PixelFormat::RGB888:
      return "RGB888";
    case PixelFormat::BGR888:
      return "BGR888";
    case PixelFormat::RGBA8888:
      return "RGBA8888";
    case PixelFormat::BGRA8888:
      return "BGRA8888";
    case PixelFormat::I420:
      return "I420";
    case PixelFormat::NV12:
      return "NV12";
    case PixelFormat::NV21:
      return "NV21";
    case PixelFormat::Unknown:
      return "Unknown";
  }
  return "Unknown";
}

const char* toString(ViewIssue issue) noexcept {
  switch (issue) {
    case ViewIssue::None:
      return "None";
    case ViewIssue::UnknownFormat:
      return "UnknownFormat";
    case ViewIssue::PlaneCount:
      return "PlaneCount";
    case ViewIssue::Extent:
      return "Extent";
    case ViewIssue::NullData:
      return "NullData";
    case ViewIssue::PlaneExtent:
      return "PlaneExtent";
    case ViewIssue::RowStride:
      return "RowStride";
    case ViewIssue::PixelStride:
      return "PixelStride";
    case ViewIssue::BufferSize:
      return "BufferSize";
  }
  return "Unknown";
}

}  // namespace nitro_onnx::vision
