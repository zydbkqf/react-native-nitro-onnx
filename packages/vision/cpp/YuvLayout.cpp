#include "nitro_onnx/vision/yuv_layout.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace nitro_onnx::vision {

namespace {

// Bytes needed to cover every sample of a plane, using its own stride.
// Returns false on overflow.
bool planeBytes(std::size_t rowStride, std::size_t pixelStride, std::int32_t width,
                std::int32_t height, std::size_t* out) noexcept {
  if (width <= 0 || height <= 0) return false;
  const std::size_t rows = static_cast<std::size_t>(height);
  const std::size_t columns = static_cast<std::size_t>(width);
  // A single-row plane has no stride rows to multiply; guarding the division
  // explicitly keeps the rows == 1 case out of a divide-by-zero.
  if (rows > 1 && rowStride > SIZE_MAX / (rows - 1)) return false;
  const std::size_t base = rows > 1 ? rowStride * (rows - 1) : 0;
  if (pixelStride > 0 && columns > SIZE_MAX / pixelStride) return false;
  const std::size_t lastRow = (columns - 1) * pixelStride + 1;
  if (base > SIZE_MAX - lastRow) return false;
  *out = base + lastRow;
  return true;
}

}  // namespace

YuvMapping mapYuv420(std::int32_t width, std::int32_t height,
                     const YuvPlaneDesc planes[3]) noexcept {
  YuvMapping out;
  if (width <= 0 || height <= 0 || planes == nullptr) return out;

  const YuvPlaneDesc& y = planes[0];
  const YuvPlaneDesc& u = planes[1];
  const YuvPlaneDesc& v = planes[2];

  // Luma: one byte per sample, no interleaving allowed.
  if (y.data == nullptr || y.pixelStride != 1 || y.rowStride < static_cast<std::size_t>(width)) {
    return out;
  }
  std::size_t yNeed = 0;
  if (!planeBytes(y.rowStride, 1, width, height, &yNeed)) return out;
  if (y.size < yNeed) return out;

  const PixelFormatInfo nvInfo = describe(PixelFormat::NV12);  // NV21 is the same shape
  std::int32_t chromaWidth = 0;
  std::int32_t chromaHeight = 0;
  if (!planeExtent(nvInfo, width, height, 1, &chromaWidth, &chromaHeight)) return out;

  // Semi-planar: both chroma planes interleaved with a two-byte pixel stride and
  // a one-byte address gap. The gap direction names the order.
  if (u.data != nullptr && v.data != nullptr && u.pixelStride == 2 && v.pixelStride == 2 &&
      u.rowStride == v.rowStride && u.rowStride >= static_cast<std::size_t>(chromaWidth) * 2) {
    const std::ptrdiff_t delta = v.data - u.data;
    if (delta == 1 || delta == -1) {
      const bool nv12 = delta == 1;  // U then V
      const PixelFormat format = nv12 ? PixelFormat::NV12 : PixelFormat::NV21;
      const std::uint8_t* base = nv12 ? u.data : v.data;
      const std::size_t size = u.size < v.size ? u.size : v.size;

      std::size_t chromaNeed = 0;
      if (!planeBytes(u.rowStride, 2, chromaWidth, chromaHeight, &chromaNeed)) return out;
      if (size < chromaNeed) return out;

      ImageView view{};
      view.width = width;
      view.height = height;
      view.format = format;
      view.planeCount = 2;
      view.planes[0] = ImagePlaneT<const std::uint8_t>{y.data, y.size, y.rowStride, 1, width, height};
      view.planes[1] = ImagePlaneT<const std::uint8_t>{base, size, u.rowStride, 2, chromaWidth,
                                                      chromaHeight};
      out.layout = nv12 ? YuvLayout::NV12 : YuvLayout::NV21;
      out.view = view;
      return out;
    }
  }

  // Planar I420: three single-component planes.
  const PixelFormatInfo i420 = describe(PixelFormat::I420);
  if (!planeExtent(i420, width, height, 1, &chromaWidth, &chromaHeight)) return out;
  if (u.data != nullptr && v.data != nullptr && u.pixelStride == 1 && v.pixelStride == 1 &&
      u.rowStride >= static_cast<std::size_t>(chromaWidth) &&
      v.rowStride >= static_cast<std::size_t>(chromaWidth)) {
    std::size_t uNeed = 0;
    std::size_t vNeed = 0;
    if (!planeBytes(u.rowStride, 1, chromaWidth, chromaHeight, &uNeed)) return out;
    if (!planeBytes(v.rowStride, 1, chromaWidth, chromaHeight, &vNeed)) return out;
    if (u.size < uNeed || v.size < vNeed) return out;

    ImageView view{};
    view.width = width;
    view.height = height;
    view.format = PixelFormat::I420;
    view.planeCount = 3;
    view.planes[0] = ImagePlaneT<const std::uint8_t>{y.data, y.size, y.rowStride, 1, width, height};
    view.planes[1] = ImagePlaneT<const std::uint8_t>{u.data, u.size, u.rowStride, 1, chromaWidth,
                                                    chromaHeight};
    view.planes[2] = ImagePlaneT<const std::uint8_t>{v.data, v.size, v.rowStride, 1, chromaWidth,
                                                    chromaHeight};
    out.layout = YuvLayout::I420;
    out.view = view;
  }
  return out;
}

const char* toString(YuvLayout layout) noexcept {
  switch (layout) {
    case YuvLayout::Unsupported:
      return "Unsupported";
    case YuvLayout::I420:
      return "I420";
    case YuvLayout::NV12:
      return "NV12";
    case YuvLayout::NV21:
      return "NV21";
  }
  return "Unknown";
}

}  // namespace nitro_onnx::vision
