#pragma once

#include <array>
#include <cstdint>

#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

namespace nitro_onnx::vision {

// A quadrilateral in source pixels. Corners are ordered top-left, top-right,
// bottom-right, bottom-left; that is the order the Paddle DB decoder returns.
using Quad = std::array<PointF, 4>;

struct WarpOptions {
  std::int32_t width = 0;
  std::int32_t height = 0;
  TensorLayout layout = TensorLayout::NCHW;
  // Empty mean/std means "no normalise". A supplied vector must have three
  // entries; the destination is always RGB.
  NormalizeOptions normalize;
};

// Samples the quad into an RGB Float32 tensor with a projective mapping. This
// is the OCR path: a rotated line's bounding rectangle contains background,
// while the quad follows the line itself. Only single-plane 8-bit formats are
// accepted; YUV must be converted first because a subsampled chroma plane
// cannot be sampled with one coordinate pair per output pixel.
NITRO_ONNX_VISION_API TensorBuffer warpQuadToTensor(const ImageView& source, const Quad& quad,
                                                    const WarpOptions& options);

struct WarpImageOptions {
  std::int32_t width = 0;
  std::int32_t height = 0;
  // RGB888 by default: document correction usually feeds a preview or a
  // recogniser, and RGBA's alpha would only ever be 255 here.
  PixelFormat format = PixelFormat::RGB888;
};

// Same projective mapping as warpQuadToTensor, but writes pixels instead of a
// normalized tensor. Only single-plane 8-bit sources and RGB888/RGBA8888/Gray8
// destinations are supported; YUV needs a colour conversion first.
NITRO_ONNX_VISION_API ImageBuffer warpQuadToImage(const ImageView& source, const Quad& quad,
                                                  const WarpImageOptions& options);

}  // namespace nitro_onnx::vision
