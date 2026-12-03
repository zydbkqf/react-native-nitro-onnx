#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include "nitro_onnx/vision/error.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"

namespace nitro_onnx::vision::internal {

// Converts a straight-alpha RGBA8888 buffer to another single-plane 8-bit
// format. Platform codecs hand back RGBA; honouring DecodeOptions::targetFormat
// costs this one pass rather than a second platform-specific decode. The source
// buffer is moved in, so a same-format request returns without a copy.
inline ImageBuffer convertFromRgba(ImageBuffer source, PixelFormat target) {
  if (source.format() == target) {
    return source;
  }
  if (source.format() != PixelFormat::RGBA8888) {
    throw Error(Error::Code::Internal,
                "format convert: source is not RGBA8888");
  }
  const PixelFormatInfo info = describe(target);
  if (info.planeCount != 1 || info.planes[0].bytesPerComponent != 1) {
    throw Error(Error::Code::UnsupportedFormat,
                "format convert: target must be a single-plane 8-bit format");
  }

  const std::int32_t width = source.width();
  const std::int32_t height = source.height();
  ImageBuffer output = ImageBuffer::alloc(width, height, target);
  const ImageView input = source.view();
  MutableImageView destination = output.mutableView();
  const std::size_t inputStride = input.planes[0].rowStride;
  const std::size_t outputStride = destination.planes[0].rowStride;
  const std::uint8_t* inputBase = input.planes[0].data;
  std::uint8_t* outputBase = destination.planes[0].data;

  for (std::int32_t y = 0; y < height; ++y) {
    const std::uint8_t* sourceRow = inputBase + static_cast<std::size_t>(y) * inputStride;
    std::uint8_t* targetRow = outputBase + static_cast<std::size_t>(y) * outputStride;
    for (std::int32_t x = 0; x < width; ++x) {
      const std::uint8_t* pixel = sourceRow + static_cast<std::size_t>(x) * 4;
      const std::uint32_t r = pixel[0];
      const std::uint32_t g = pixel[1];
      const std::uint32_t b = pixel[2];
      const std::uint32_t a = pixel[3];
      std::uint8_t* out = targetRow + static_cast<std::size_t>(x) * info.channels;
      switch (target) {
        case PixelFormat::RGBA8888:
          out[0] = static_cast<std::uint8_t>(r);
          out[1] = static_cast<std::uint8_t>(g);
          out[2] = static_cast<std::uint8_t>(b);
          out[3] = static_cast<std::uint8_t>(a);
          break;
        case PixelFormat::BGRA8888:
          out[0] = static_cast<std::uint8_t>(b);
          out[1] = static_cast<std::uint8_t>(g);
          out[2] = static_cast<std::uint8_t>(r);
          out[3] = static_cast<std::uint8_t>(a);
          break;
        case PixelFormat::RGB888:
          out[0] = static_cast<std::uint8_t>(r);
          out[1] = static_cast<std::uint8_t>(g);
          out[2] = static_cast<std::uint8_t>(b);
          break;
        case PixelFormat::BGR888:
          out[0] = static_cast<std::uint8_t>(b);
          out[1] = static_cast<std::uint8_t>(g);
          out[2] = static_cast<std::uint8_t>(r);
          break;
        case PixelFormat::Gray8:
          // BT.601 luma, matching the vendored decoder's integer weights.
          out[0] = static_cast<std::uint8_t>((76 * r + 150 * g + 30 * b) >> 8);
          break;
        default:
          throw Error(Error::Code::UnsupportedFormat,
                      "format convert: target format is not convertible from RGBA");
      }
    }
  }
  return output;
}

}  // namespace nitro_onnx::vision::internal
