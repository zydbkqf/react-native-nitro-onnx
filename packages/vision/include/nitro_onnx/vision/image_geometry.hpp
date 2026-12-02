#pragma once

#include <cstdint>
#include <string>

#include "nitro_onnx/vision/export.hpp"

namespace nitro_onnx::vision {

// Continuous coordinates, no half-pixel offset: the continuous domain is
// [0, W] x [0, H] and pixel i covers [i, i+1), centre at i + 0.5. Boxes use the
// same domain (pixel edge semantics) and are always xyxy. The pixel-centre
// convention some detectors emit belongs to the model adapter, not to Vision.
struct PointF {
  float x = 0.0f;
  float y = 0.0f;
};

struct BoxF {
  float x0 = 0.0f;
  float y0 = 0.0f;
  float x1 = 0.0f;
  float y1 = 0.0f;
};

// P1 is scale + translation only: [ sx 0 tx ; 0 sy ty ]. No rotation, no shear,
// no perspective. A 3x3 matrix would advertise an affine sampler we do not
// implement.
//
// The `source` of a geometry is always the image handed to apply(). A crop
// inside a plan is folded into the translation, never materialised as an
// intermediate buffer, so detection boxes map straight back to the original
// image without the caller knowing what the plan did internally.
class NITRO_ONNX_VISION_API ImageGeometry {
public:
  // 1:1 identity over a 1x1 image. Every default-constructed geometry is usable.
  ImageGeometry() noexcept;

  // Throws InvalidArgument when any extent is non-positive, a scale is not
  // finite or not positive, or a translation is not finite. Scale is checked
  // rather than translation: Fill's centre crop yields a negative tx and Fit's
  // padding a positive one, both normal.
  static ImageGeometry fromAffine(std::int32_t sourceWidth, std::int32_t sourceHeight,
                                  std::int32_t outputWidth, std::int32_t outputHeight,
                                  float sx, float sy, float tx, float ty);

  std::int32_t sourceWidth() const noexcept;
  std::int32_t sourceHeight() const noexcept;
  std::int32_t outputWidth() const noexcept;
  std::int32_t outputHeight() const noexcept;

  // The six coefficients of [ sx 0 tx ; 0 sy ty ].
  const float* sourceToOutput() const noexcept;
  const float* outputToSource() const noexcept;

  PointF mapPointToOutput(PointF sourcePoint) const noexcept;
  PointF mapPointToSource(PointF outputPoint) const noexcept;

  // Corners are mapped with the affine and re-ordered so x0 <= x1, y0 <= y1.
  BoxF mapBoxToOutput(BoxF sourceBox) const noexcept;
  BoxF mapBoxToSource(BoxF outputBox) const noexcept;

  // One readable line, "sw x sh -> ow x oh | sx .. sy .. tx .. ty ..". The first
  // thing to look at when a model's numbers disagree with the training pipeline.
  std::string describe() const;

private:
  ImageGeometry(std::int32_t sourceWidth, std::int32_t sourceHeight,
                std::int32_t outputWidth, std::int32_t outputHeight) noexcept;

  std::int32_t sourceWidth_;
  std::int32_t sourceHeight_;
  std::int32_t outputWidth_;
  std::int32_t outputHeight_;
  float toOutput_[6];   // sx, 0, tx, 0, sy, ty
  float toSource_[6];
};

}  // namespace nitro_onnx::vision
