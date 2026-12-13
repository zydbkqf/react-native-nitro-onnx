// ------------------------------------------------------------------------------
// Generated-type to native-type conversions, in one header.
//
// Every mapping lives here rather than inside the objects: the objects then only
// decide lifetime and threading, and a wrong enum is one grep away instead of
// buried in three files. The generated enums are closed, so the switches are
// exhaustive and a new spec value fails to compile rather than silently
// falling through to a default.
//
// The generated headers are included by their `nitrogen/...` path, never by
// bare name: text and vision both emit `DecodeOptions.hpp`, `DetectOptions.hpp`
// and `SegmentOptions.hpp`, so an app with both packages installed would
// otherwise pick whichever one the header map resolved first.
// ------------------------------------------------------------------------------
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "nitrogen/generated/shared/c++/AlphaAssociation.hpp"
#include "nitrogen/generated/shared/c++/AlphaMode.hpp"
#include "nitrogen/generated/shared/c++/ColorMatrix.hpp"
#include "nitrogen/generated/shared/c++/CropBox.hpp"
#include "nitrogen/generated/shared/c++/DecodeOptions.hpp"
#include "nitrogen/generated/shared/c++/ImageGeometry.hpp"
#include "nitrogen/generated/shared/c++/ImageSpec.hpp"
#include "nitrogen/generated/shared/c++/Interpolation.hpp"
#include "nitrogen/generated/shared/c++/NormalizeConfig.hpp"
#include "nitrogen/generated/shared/c++/PipelineConfig.hpp"
#include "nitrogen/generated/shared/c++/PipelineOutputSpec.hpp"
#include <nitrogen/generated/shared/c++/PixelFormat.hpp>
#include <nitrogen/generated/shared/c++/ResizeMode.hpp>
#include "nitrogen/generated/shared/c++/TensorDType.hpp"
#include "nitrogen/generated/shared/c++/TensorLayout.hpp"

#include "nitro_onnx/vision/decode.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace margelo::nitro::onnx::vision {

namespace nv = nitro_onnx::vision;

inline nv::PixelFormat toNativePixelFormat(PixelFormat format) {
  switch (format) {
    case PixelFormat::GRAY8:
      return nv::PixelFormat::Gray8;
    case PixelFormat::RGB888:
      return nv::PixelFormat::RGB888;
    case PixelFormat::BGR888:
      return nv::PixelFormat::BGR888;
    case PixelFormat::RGBA8888:
      return nv::PixelFormat::RGBA8888;
    case PixelFormat::BGRA8888:
      return nv::PixelFormat::BGRA8888;
    case PixelFormat::I420:
      return nv::PixelFormat::I420;
    case PixelFormat::NV12:
      return nv::PixelFormat::NV12;
    case PixelFormat::NV21:
      return nv::PixelFormat::NV21;
  }
  throw std::invalid_argument("Unknown pixel format");
}

inline PixelFormat toJsPixelFormat(nv::PixelFormat format) {
  switch (format) {
    case nv::PixelFormat::Gray8:
      return PixelFormat::GRAY8;
    case nv::PixelFormat::RGB888:
      return PixelFormat::RGB888;
    case nv::PixelFormat::BGR888:
      return PixelFormat::BGR888;
    case nv::PixelFormat::RGBA8888:
      return PixelFormat::RGBA8888;
    case nv::PixelFormat::BGRA8888:
      return PixelFormat::BGRA8888;
    case nv::PixelFormat::I420:
      return PixelFormat::I420;
    case nv::PixelFormat::NV12:
      return PixelFormat::NV12;
    case nv::PixelFormat::NV21:
      return PixelFormat::NV21;
    case nv::PixelFormat::Unknown:
      break;
  }
  throw std::invalid_argument("Pixel format is not representable in the spec");
}

inline nv::TensorLayout toNativeLayout(TensorLayout layout) {
  return layout == TensorLayout::NCHW ? nv::TensorLayout::NCHW : nv::TensorLayout::NHWC;
}

inline TensorLayout toJsLayout(nv::TensorLayout layout) {
  return layout == nv::TensorLayout::NCHW ? TensorLayout::NCHW : TensorLayout::NHWC;
}

// JS numbers are doubles; an extent that is not a whole positive number is a
// caller bug, and truncating it would build a plan for the wrong geometry.
// The extent is an image dimension, so it has to be a positive whole number that
// fits std::int32_t. Test the double before converting: casting a NaN, an
// infinity or anything outside int64's range to an integer is undefined
// behaviour, and "convert then compare back" would already be too late. The
// int32 upper bound matters on its own — a value can be a perfectly good int64
// and still wrap when narrowed.
inline std::int32_t toExtent(double value, const char* name) {
  if (!std::isfinite(value) || value <= 0.0) {
    throw std::invalid_argument(std::string(name) + " must be a positive whole number");
  }
  if (value > static_cast<double>(std::numeric_limits<std::int32_t>::max())) {
    throw std::invalid_argument(std::string(name) + " must not exceed " +
                                std::to_string(std::numeric_limits<std::int32_t>::max()));
  }
  if (value != std::trunc(value)) {
    throw std::invalid_argument(std::string(name) + " must be a positive whole number");
  }
  return static_cast<std::int32_t>(value);
}

inline std::vector<double> toJsShape(const std::vector<std::int64_t>& shape) {
  std::vector<double> result;
  result.reserve(shape.size());
  for (std::int64_t extent : shape) {
    result.push_back(static_cast<double>(extent));
  }
  return result;
}

inline ImageGeometry toJsGeometry(const nv::ImageGeometry& geometry) {
  const float* forward = geometry.sourceToOutput();
  const float* inverse = geometry.outputToSource();
  ImageGeometry result;
  result.sourceWidth = static_cast<double>(geometry.sourceWidth());
  result.sourceHeight = static_cast<double>(geometry.sourceHeight());
  result.outputWidth = static_cast<double>(geometry.outputWidth());
  result.outputHeight = static_cast<double>(geometry.outputHeight());
  result.sourceToOutput.assign(forward, forward + 6);
  result.outputToSource.assign(inverse, inverse + 6);
  return result;
}

inline nv::ResizeMode toNativeResizeMode(ResizeMode mode) {
  switch (mode) {
    case ResizeMode::STRETCH:
      return nv::ResizeMode::Stretch;
    case ResizeMode::FIT:
      return nv::ResizeMode::Fit;
    case ResizeMode::FILL:
      return nv::ResizeMode::Fill;
  }
  throw std::invalid_argument("Unknown resize mode");
}

inline nv::Interpolation toNativeInterpolation(Interpolation interpolation) {
  switch (interpolation) {
    case Interpolation::NEAREST:
      return nv::Interpolation::Nearest;
    case Interpolation::BILINEAR:
      return nv::Interpolation::Bilinear;
    case Interpolation::AREA:
      return nv::Interpolation::Area;
  }
  throw std::invalid_argument("Unknown interpolation");
}

inline nv::AlphaAssociation toNativeAlphaAssociation(AlphaAssociation association) {
  return association == AlphaAssociation::PREMULTIPLIED ? nv::AlphaAssociation::Premultiplied
                                                        : nv::AlphaAssociation::Straight;
}

inline nv::AlphaMode toNativeAlphaMode(AlphaMode mode) {
  switch (mode) {
    case AlphaMode::DROP:
      return nv::AlphaMode::Drop;
    case AlphaMode::KEEP:
      return nv::AlphaMode::Keep;
    case AlphaMode::PREMULTIPLY:
      return nv::AlphaMode::Premultiply;
  }
  throw std::invalid_argument("Unknown alpha mode");
}

inline nv::PreprocessOptions toNativeOptions(const PipelineConfig& config) {
  nv::PreprocessOptions options;
  options.outputWidth = toExtent(config.output.width, "output.width");
  options.outputHeight = toExtent(config.output.height, "output.height");
  options.outputFormat = toNativePixelFormat(config.output.format);
  if (config.output.layout.has_value()) {
    options.layout = toNativeLayout(*config.output.layout);
  }
  if (config.resizeMode.has_value()) {
    options.resizeMode = toNativeResizeMode(*config.resizeMode);
  }
  if (config.interpolation.has_value()) {
    options.interpolation = toNativeInterpolation(*config.interpolation);
  }
  if (config.crop.has_value()) {
    const CropBox& crop = *config.crop;
    options.crop = nv::BoxF{
        .x0 = static_cast<float>(crop.x),
        .y0 = static_cast<float>(crop.y),
        .x1 = static_cast<float>(crop.x + crop.width),
        .y1 = static_cast<float>(crop.y + crop.height),
    };
  }
  if (config.colorMatrix.has_value()) {
    const ColorMatrix& matrix = *config.colorMatrix;
    nv::YuvMatrix native;
    native.space = matrix.space == ColorSpace::BT709 ? nv::ColorSpace::BT709 : nv::ColorSpace::BT601;
    native.range = matrix.range == ColorRange::FULL ? nv::ColorRange::Full : nv::ColorRange::Limited;
    options.colorMatrix = native;
  }
  if (config.alphaAssociation.has_value()) {
    options.alphaAssociation = toNativeAlphaAssociation(*config.alphaAssociation);
  }
  if (config.alphaMode.has_value()) {
    options.alphaMode = toNativeAlphaMode(*config.alphaMode);
  }
  if (config.normalize.has_value()) {
    const NormalizeConfig& normalize = *config.normalize;
    nv::NormalizeOptions native;
    if (normalize.scale.has_value()) {
      native.scale = static_cast<float>(*normalize.scale);
    }
    if (normalize.meanNormalized.has_value()) {
      native.meanNormalized.assign(normalize.meanNormalized->begin(),
                                   normalize.meanNormalized->end());
    }
    if (normalize.stdNormalized.has_value()) {
      native.stdNormalized.assign(normalize.stdNormalized->begin(),
                                  normalize.stdNormalized->end());
    }
    options.normalize = std::move(native);
  }
  return options;
}

inline nv::DecodeOptions toNativeDecodeOptions(const DecodeOptions& config) {
  nv::DecodeOptions options;
  if (config.targetFormat.has_value()) {
    options.targetFormat = toNativePixelFormat(*config.targetFormat);
  }
  if (config.orientation.has_value()) {
    options.orientation = *config.orientation == OrientationPolicy::IGNORE ? nv::Orientation::Ignore
                                                                          : nv::Orientation::Apply;
  }
  if (config.scaleDenomHint.has_value()) {
    // 1/2/1/4/1/8 are the only DCT scales libjpeg-turbo offers; anything else
    // would produce a smaller image than the caller asked for.
    const double hint = *config.scaleDenomHint;
    if (hint != 1.0 && hint != 2.0 && hint != 4.0 && hint != 8.0) {
      throw std::invalid_argument("scaleDenomHint must be 1, 2, 4 or 8");
    }
    options.scaleDenomHint = static_cast<std::uint8_t>(hint);
  }
  return options;
}

// A view over a described-but-not-yet-existing image, for compiling a plan
// before the first frame arrives.
//
// Safe because compile() only plans: it validates the view's geometry and never
// touches a pixel. The data pointer is a non-dereferenceable sentinel rather
// than a real allocation, so asking for a 4K pipeline does not allocate 33 MB
// of pixels nobody will look at.
inline nv::ImageView makeSpecView(const ImageSpec& spec) {
  const std::int32_t width = toExtent(spec.width, "input.width");
  const std::int32_t height = toExtent(spec.height, "input.height");
  const nv::PixelFormat format = toNativePixelFormat(spec.format);
  const nv::PixelFormatInfo info = nv::describe(format);
  if (info.planeCount == 0) {
    throw std::invalid_argument("input.format is not a supported source format");
  }

  nv::ImageView view;
  view.width = width;
  view.height = height;
  view.format = format;
  view.planeCount = info.planeCount;
  constexpr std::uintptr_t kSentinel = 0x1000;
  for (std::uint8_t plane = 0; plane < info.planeCount; ++plane) {
    const nv::PlaneFormatInfo& planeInfo = info.planes[plane];
    std::int32_t planeWidth = 0;
    std::int32_t planeHeight = 0;
    if (!nv::planeExtent(info, width, height, plane, &planeWidth, &planeHeight) ||
        planeWidth <= 0 || planeHeight <= 0) {
      throw std::invalid_argument("input extent is too small for a subsampled format");
    }
    const std::size_t sampleBytes = nv::bytesPerSample(planeInfo);
    nv::ImagePlaneT<const std::uint8_t>& out = view.planes[plane];
    out.data = reinterpret_cast<const std::uint8_t*>(kSentinel);
    out.pixelStride = sampleBytes;
    out.rowStride = static_cast<std::size_t>(planeWidth) * sampleBytes;
    out.width = planeWidth;
    out.height = planeHeight;
    // Same last-byte arithmetic checkView performs: a short size would be
    // rejected as BufferSize, and the plan would never compile.
    out.size = out.rowStride * static_cast<std::size_t>(planeHeight - 1) +
               static_cast<std::size_t>(planeWidth - 1) * sampleBytes + sampleBytes;
  }
  return view;
}

}  // namespace margelo::nitro::onnx::vision
