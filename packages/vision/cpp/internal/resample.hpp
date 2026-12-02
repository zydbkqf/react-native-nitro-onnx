#pragma once

#include <cstdint>

#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace nitro_onnx::vision::internal {

enum class BorderMode : std::uint8_t { Clamp, Constant };

// The single internal sampling contract. It deliberately carries no geometry:
// the plan derives destination extents and the crop rectangle, and this struct
// only describes "sample this rectangle of the source into that extent". A
// caller cannot build one that disagrees with the stored ImageGeometry because
// nothing but PreprocessPlan can reach this header.
struct ResampleSpec {
  BoxF sourceRoi;                              // [x0,x1) x [y0,y1), source pixels
  std::int32_t destinationWidth = 0;           // realized extent, not padded output
  std::int32_t destinationHeight = 0;
  std::int32_t sourceChannels = 0;
  std::int32_t destinationChannels = 0;
  const std::int32_t* channelMap = nullptr;    // dst c <- src channel channelMap[c]
  Interpolation interpolation = Interpolation::Bilinear;
  BorderMode borderMode = BorderMode::Clamp;
};

// dst is a sub-window of the plan output: its width/height are the realized
// extent and its data pointers already point at the padding offset. Taps that
// fall outside the source clamp; padding is filled by the caller afterwards.
//
// Throws InvalidArgument / UnsupportedOperation; never returns garbage on a
// mismatch (a mismatch here produces plausible-looking pixels, which is the
// hardest kind of bug to find).
NITRO_ONNX_VISION_API void resample(const ImageView& src, const ResampleSpec& spec,
                                    const MutableImageView& dst);

// Separable support width hint used to decide the row chunk handed to
// parallelFor. Exposed for tests only.
NITRO_ONNX_VISION_API std::size_t resampleRowChunk(std::int32_t destinationWidth,
                                                   std::int32_t destinationChannels);

}  // namespace nitro_onnx::vision::internal
