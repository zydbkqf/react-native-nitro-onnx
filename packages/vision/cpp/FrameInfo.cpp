#include "nitro_onnx/vision/frame_info.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "nitro_onnx/vision/error.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"

namespace nitro_onnx::vision {
namespace {

struct Rotation {
  bool swapExtent = false;
  int dx = 0;
  int dy = 0;
  // dst = M * src + offset, with M one of the eight dihedral matrices.
  int m00 = 1, m01 = 0, m10 = 0, m11 = 1;
};

Rotation rotationOf(FrameOrientation orientation, int width, int height) {
  switch (orientation) {
    case FrameOrientation::Up: return {false, 0, 0, 1, 0, 0, 1};
    case FrameOrientation::Rotate90: return {true, height - 1, 0, 0, -1, 1, 0};
    case FrameOrientation::Rotate180: return {false, width - 1, height - 1, -1, 0, 0, -1};
    case FrameOrientation::Rotate270: return {true, 0, width - 1, 0, 1, -1, 0};
    case FrameOrientation::FlipHorizontal: return {false, width - 1, 0, -1, 0, 0, 1};
    case FrameOrientation::FlipVertical: return {false, 0, height - 1, 1, 0, 0, -1};
    case FrameOrientation::Transpose: return {true, 0, 0, 0, 1, 1, 0};
    case FrameOrientation::Transverse: return {true, height - 1, width - 1, 0, -1, -1, 0};
  }
  return {};
}

}  // namespace

OrientedFrame orientFrame(const FrameInfo& frame) {
  if (!frame.image) {
    throw Error(Error::Code::InvalidArgument, "frame: image is missing");
  }
  const ImageView& src = frame.image->view();
  if (frame.orientation == FrameOrientation::Up) {
    return {frame.image, src};
  }
  const PixelFormatInfo info = describe(src.format);
  if (isSubsampled(info)) {
    throw Error(Error::Code::UnsupportedOperation,
                "frame: oriented YUV frames need chroma-aware rotation");
  }
  const Rotation r = rotationOf(frame.orientation, src.width, src.height);
  const std::int32_t outWidth = r.swapExtent ? src.height : src.width;
  const std::int32_t outHeight = r.swapExtent ? src.width : src.height;
  ImageBuffer dst = ImageBuffer::alloc(outWidth, outHeight, src.format, 1);
  MutableImageView out = dst.mutableView();
  const std::size_t sampleBytes = out.planes[0].pixelStride;
  for (std::int32_t y = 0; y < src.height; ++y) {
    const std::uint8_t* row = src.planes[0].data + static_cast<std::size_t>(y) * src.planes[0].rowStride;
    for (std::int32_t x = 0; x < src.width; ++x) {
      const int nx = r.m00 * x + r.m01 * y + r.dx;
      const int ny = r.m10 * x + r.m11 * y + r.dy;
      std::uint8_t* pixel = out.planes[0].data +
                           static_cast<std::size_t>(ny) * out.planes[0].rowStride +
                           static_cast<std::size_t>(nx) * sampleBytes;
      std::memcpy(pixel, row + static_cast<std::size_t>(x) * src.planes[0].pixelStride,
                  std::min(sampleBytes, src.planes[0].pixelStride));
    }
  }
  auto buffer = std::make_shared<const ImageBuffer>(std::move(dst));
  auto image = nativeImage(buffer);
  return {image, image->view()};
}

PreprocessOptions framePreprocessOptions(const FrameInfo& frame, PreprocessOptions options) {
  if (frame.yuv.has_value()) {
    options.colorMatrix = frame.yuv;
  }
  return options;
}

}  // namespace nitro_onnx::vision
