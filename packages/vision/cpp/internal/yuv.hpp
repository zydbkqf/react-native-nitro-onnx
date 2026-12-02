#pragma once

#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace nitro_onnx::vision::internal {

// Converts I420 / NV12 / NV21 into packed RGB888 at the luma resolution.
//
// Chroma is sampled nearest-neighbour (the co-sited sample for the 2x2 luma
// block): P1 does not implement bilinear chroma upsampling, which would need
// edge-aware filters to be worth its cost. This is documented, not accidental.
//
// Rejects anything that is not one of those three formats, and any plane whose
// stored extent or stride disagrees with the luma extent.
NITRO_ONNX_VISION_API void convertYuvToRgb(const ImageView& src, const YuvMatrix& matrix,
                                           const MutableImageView& rgb);

}  // namespace nitro_onnx::vision::internal
