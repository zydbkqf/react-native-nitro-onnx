#pragma once

#include <array>
#include <cstdint>

#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"
#include "nitro_onnx/vision/image_view.hpp"

namespace nitro_onnx::vision {

// Similarity-aligns the five ArcFace landmarks (left eye, right eye, nose,
// mouth-left, mouth-right) to the canonical 112x112 template and samples the
// source into a new RGB888 image. The template is scaled when the model's input
// is not 112x112.
//
// Rejects non-finite landmarks, a degenerate triangle/scale and a source format
// that is not single-plane Gray8/RGB/BGR/RGBA/BGRA. The output is a fresh
// buffer; the source may be freed after this returns.
NITRO_ONNX_VISION_API ImageBuffer alignFace(const ImageView& source,
                                            const std::array<PointF, 5>& landmarks,
                                            std::int32_t width, std::int32_t height);

}  // namespace nitro_onnx::vision
