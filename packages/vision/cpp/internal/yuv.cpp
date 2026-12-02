#include "internal/yuv.hpp"

#include "internal/resample.hpp"
#include "internal/yuv_color.hpp"

#include <algorithm>
#include <cmath>

#include "nitro_onnx/core/parallel.hpp"
#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision::internal {
namespace {

std::uint8_t clampByte(float value) {
  if (value <= 0.0f) {
    return 0;
  }
  if (value >= 255.0f) {
    return 255;
  }
  return static_cast<std::uint8_t>(value + 0.5f);
}

void validate(const ImageView& src, const MutableImageView& rgb) {
  if (src.format != PixelFormat::I420 && src.format != PixelFormat::NV12 &&
      src.format != PixelFormat::NV21) {
    throw Error(Error::Code::UnsupportedOperation, "yuv: only I420 / NV12 / NV21 are converted");
  }
  if (rgb.format != PixelFormat::RGB888 || rgb.planeCount != 1) {
    throw Error(Error::Code::InvalidArgument, "yuv: the destination must be packed RGB888");
  }
  const auto& luma = src.planes[0];
  const auto& out = rgb.planes[0];
  if (out.width != luma.width || out.height != luma.height) {
    throw Error(Error::Code::InvalidArgument, "yuv: destination extent differs from the luma plane");
  }
  const std::int32_t chromaWidth = (luma.width + 1) / 2;
  const std::int32_t chromaHeight = (luma.height + 1) / 2;
  if (src.format == PixelFormat::I420) {
    if (src.planeCount != 3 || src.planes[1].width != chromaWidth ||
        src.planes[1].height != chromaHeight || src.planes[2].width != chromaWidth ||
        src.planes[2].height != chromaHeight) {
      throw Error(Error::Code::InvalidArgument, "yuv: I420 chroma planes have the wrong extent");
    }
  } else {
    if (src.planeCount != 2 || src.planes[1].width != chromaWidth ||
        src.planes[1].height != chromaHeight || src.planes[1].pixelStride < 2) {
      throw Error(Error::Code::InvalidArgument, "yuv: interleaved chroma plane has the wrong extent");
    }
  }
}

}  // namespace

void convertYuvToRgb(const ImageView& src, const YuvMatrix& matrix, const MutableImageView& rgb) {
  validate(src, rgb);

  const YuvCoefficients coefficients = yuvCoefficientsFor(matrix);
  const auto& luma = src.planes[0];
  const auto& chromaA = src.planes[1];
  const auto& chromaB = src.planes[2];
  auto& out = rgb.planes[0];
  const bool interleaved = src.format != PixelFormat::I420;
  // NV21 stores V before U; NV12 stores U before V.
  const bool swapped = src.format == PixelFormat::NV21;

  auto convertRows = [&](std::int32_t y) {
    const std::uint8_t* lumaRow = luma.data + static_cast<std::size_t>(y) * luma.rowStride;
    const std::int32_t chromaY = y / 2;
    std::uint8_t* outRow = out.data + static_cast<std::size_t>(y) * out.rowStride;
    for (std::int32_t x = 0; x < luma.width; ++x) {
      const std::int32_t chromaX = x / 2;
      float u = 128.0f;
      float v = 128.0f;
      if (interleaved) {
        const std::uint8_t* pair =
            chromaA.data + static_cast<std::size_t>(chromaY) * chromaA.rowStride +
            static_cast<std::size_t>(chromaX) * chromaA.pixelStride;
        u = static_cast<float>(pair[swapped ? 1 : 0]);
        v = static_cast<float>(pair[swapped ? 0 : 1]);
      } else {
        u = static_cast<float>(chromaA.data[static_cast<std::size_t>(chromaY) * chromaA.rowStride +
                                                  static_cast<std::size_t>(chromaX) *
                                                      chromaA.pixelStride]);
        v = static_cast<float>(chromaB.data[static_cast<std::size_t>(chromaY) * chromaB.rowStride +
                                                  static_cast<std::size_t>(chromaX) *
                                                      chromaB.pixelStride]);
      }

      const float lumaValue = static_cast<float>(
          lumaRow[static_cast<std::size_t>(x) * luma.pixelStride]);
      float rgb[3];
      yuvToRgb(lumaValue, u, v, coefficients, rgb);

      std::uint8_t* pixel = outRow + static_cast<std::size_t>(x) * 3;
      pixel[0] = clampByte(rgb[0]);
      pixel[1] = clampByte(rgb[1]);
      pixel[2] = clampByte(rgb[2]);
    }
  };

  const std::size_t chunk = resampleRowChunk(luma.width, 3);
  core::parallelFor(0, static_cast<std::size_t>(luma.height), chunk, convertRows);
}

}  // namespace nitro_onnx::vision::internal
