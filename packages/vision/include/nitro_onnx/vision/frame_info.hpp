#pragma once

#include <cstdint>
#include <memory>
#include <optional>

#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace nitro_onnx::vision {

// EXIF orientation values, named by the transform the decoder must apply to
// reach the upright image. Keeping the numeric EXIF meaning out of the type
// stops 1/6/3/8 from being confused with rotation degrees.
enum class FrameOrientation : std::uint8_t {
  Up = 0,
  Rotate90 = 1,
  Rotate180 = 2,
  Rotate270 = 3,
  FlipHorizontal = 4,
  FlipVertical = 5,
  Transpose = 6,
  Transverse = 7,
};

// A camera or decoder frame before preprocessing.
//
// `image` keeps its pixels alive; the frame adds the metadata the buffer cannot
// carry. FrameOrientation is applied before crop, so a crop box is always expressed
// in upright coordinates. A subsampled frame must set `yuv`, because there is no
// safe default matrix.
struct FrameInfo {
  std::shared_ptr<const NativeImage> image;
  FrameOrientation orientation = FrameOrientation::Up;
  std::optional<YuvMatrix> yuv;
  std::uint64_t timestampNs = 0;
  std::uint64_t sequence = 0;
};

// An upright view over the same pixels when orientation is Up, otherwise over a
// rotated copy. The returned handle owns that copy, so the view stays valid for
// as long as the caller keeps it.
struct OrientedFrame {
  std::shared_ptr<const NativeImage> image;
  ImageView view;
};

// Throws InvalidArgument for a missing image or a non-packed format that would
// need an orientation transform; YUV rotation is not implemented because the
// chroma planes would need chroma-aware sampling. Up is always accepted without
// a copy.
NITRO_ONNX_VISION_API OrientedFrame orientFrame(const FrameInfo& frame);

// Copies frame metadata into plan options: `yuv` becomes colorMatrix. Does not
// touch orientation; call orientFrame first, then compile against its view.
NITRO_ONNX_VISION_API PreprocessOptions framePreprocessOptions(const FrameInfo& frame,
                                                               PreprocessOptions options);

}  // namespace nitro_onnx::vision
