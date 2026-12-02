#include "nitro_onnx/vision/image_geometry.hpp"

#include <cmath>
#include <cstdio>

#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {

ImageGeometry::ImageGeometry() noexcept
    : sourceWidth_(1),
      sourceHeight_(1),
      outputWidth_(1),
      outputHeight_(1),
      toOutput_{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f},
      toSource_{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f} {}

ImageGeometry::ImageGeometry(std::int32_t sourceWidth, std::int32_t sourceHeight,
                             std::int32_t outputWidth, std::int32_t outputHeight) noexcept
    : ImageGeometry() {
  sourceWidth_ = sourceWidth;
  sourceHeight_ = sourceHeight;
  outputWidth_ = outputWidth;
  outputHeight_ = outputHeight;
}

ImageGeometry ImageGeometry::fromAffine(std::int32_t sourceWidth, std::int32_t sourceHeight,
                                        std::int32_t outputWidth, std::int32_t outputHeight,
                                        float sx, float sy, float tx, float ty) {
  if (sourceWidth <= 0 || sourceHeight <= 0 || outputWidth <= 0 || outputHeight <= 0) {
    throw Error(Error::Code::InvalidArgument, "ImageGeometry requires positive extents");
  }
  // `sx > 0` already rejects NaN; isfinite additionally rejects infinities and
  // catches tx/ty, where any finite value is legitimate.
  if (!std::isfinite(sx) || !std::isfinite(sy) || !std::isfinite(tx) || !std::isfinite(ty)) {
    throw Error(Error::Code::InvalidArgument, "ImageGeometry requires finite coefficients");
  }
  if (!(sx > 0.0f) || !(sy > 0.0f)) {
    throw Error(Error::Code::InvalidArgument,
                "ImageGeometry requires positive scale; the translation may be negative");
  }

  ImageGeometry geometry(sourceWidth, sourceHeight, outputWidth, outputHeight);
  geometry.toOutput_[0] = sx;
  geometry.toOutput_[1] = 0.0f;
  geometry.toOutput_[2] = tx;
  geometry.toOutput_[3] = 0.0f;
  geometry.toOutput_[4] = sy;
  geometry.toOutput_[5] = ty;

  geometry.toSource_[0] = 1.0f / sx;
  geometry.toSource_[1] = 0.0f;
  geometry.toSource_[2] = -tx / sx;
  geometry.toSource_[3] = 0.0f;
  geometry.toSource_[4] = 1.0f / sy;
  geometry.toSource_[5] = -ty / sy;
  return geometry;
}

std::int32_t ImageGeometry::sourceWidth() const noexcept { return sourceWidth_; }
std::int32_t ImageGeometry::sourceHeight() const noexcept { return sourceHeight_; }
std::int32_t ImageGeometry::outputWidth() const noexcept { return outputWidth_; }
std::int32_t ImageGeometry::outputHeight() const noexcept { return outputHeight_; }

const float* ImageGeometry::sourceToOutput() const noexcept { return toOutput_; }
const float* ImageGeometry::outputToSource() const noexcept { return toSource_; }

PointF ImageGeometry::mapPointToOutput(PointF sourcePoint) const noexcept {
  return {toOutput_[0] * sourcePoint.x + toOutput_[2],
          toOutput_[4] * sourcePoint.y + toOutput_[5]};
}

PointF ImageGeometry::mapPointToSource(PointF outputPoint) const noexcept {
  return {toSource_[0] * outputPoint.x + toSource_[2],
          toSource_[4] * outputPoint.y + toSource_[5]};
}

namespace {

BoxF ordered(const PointF& a, const PointF& b) noexcept {
  return {a.x < b.x ? a.x : b.x, a.y < b.y ? a.y : b.y, a.x < b.x ? b.x : a.x,
          a.y < b.y ? b.y : a.y};
}

}  // namespace

BoxF ImageGeometry::mapBoxToOutput(BoxF sourceBox) const noexcept {
  return ordered(mapPointToOutput({sourceBox.x0, sourceBox.y0}),
                 mapPointToOutput({sourceBox.x1, sourceBox.y1}));
}

BoxF ImageGeometry::mapBoxToSource(BoxF outputBox) const noexcept {
  return ordered(mapPointToSource({outputBox.x0, outputBox.y0}),
                 mapPointToSource({outputBox.x1, outputBox.y1}));
}

std::string ImageGeometry::describe() const {
  char buffer[192];
  std::snprintf(buffer, sizeof(buffer), "%dx%d -> %dx%d | sx %.6f sy %.6f tx %.3f ty %.3f",
                sourceWidth_, sourceHeight_, outputWidth_, outputHeight_, toOutput_[0],
                toOutput_[4], toOutput_[2], toOutput_[5]);
  return std::string(buffer);
}

}  // namespace nitro_onnx::vision
