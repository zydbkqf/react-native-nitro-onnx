#include "nitro_onnx/vision/preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>

#include "internal/fused_kernel.hpp"
#include "internal/resample.hpp"
#include "internal/yuv.hpp"
#include "internal/yuv_color.hpp"
#include "nitro_onnx/core/parallel.hpp"
#include "nitro_onnx/vision/error.hpp"
#include "nitro_onnx/vision/image_view.hpp"

namespace nitro_onnx::vision {
namespace {

constexpr std::size_t kPlanAlignment = 64;

std::size_t alignUp(std::size_t value, std::size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

std::size_t checkedMultiply(std::size_t lhs, std::size_t rhs, const char* what) {
  if (lhs != 0 && rhs > std::numeric_limits<std::size_t>::max() / lhs) {
    throw Error(Error::Code::InvalidArgument, std::string("preprocess: ") + what + " overflows");
  }
  return lhs * rhs;
}

std::int32_t roundSize(std::int32_t extent, float scale) {
  const float scaled = static_cast<float>(extent) * scale;
  const std::int32_t rounded = static_cast<std::int32_t>(std::floor(scaled + 0.5f));
  return std::max<std::int32_t>(1, rounded);
}

// Semantic channel order: index 0..3 means R, G, B, A. The value is the
// component index inside the stored pixel.
struct Layout {
  std::int32_t channels = 3;
  std::int32_t order[4] = {0, 1, 2, 3};
  bool gray = false;
};

Layout layoutOf(PixelFormat format) {
  switch (format) {
    case PixelFormat::Gray8:
      return {1, {0, 0, 0, 0}, true};
    case PixelFormat::RGB888:
      return {3, {0, 1, 2, 3}, false};
    case PixelFormat::BGR888:
      return {3, {2, 1, 0, 3}, false};
    case PixelFormat::RGBA8888:
      return {4, {0, 1, 2, 3}, false};
    case PixelFormat::BGRA8888:
      return {4, {2, 1, 0, 3}, false};
    default:
      throw Error(Error::Code::UnsupportedFormat, "preprocess: pixel format is not 8-bit interleaved");
  }
}

// How the format stores channels: element i is the semantic index of the i-th
// stored component.
std::vector<std::int32_t> storageOrder(PixelFormat format) {
  switch (format) {
    case PixelFormat::Gray8:
      return {0};
    case PixelFormat::RGB888:
      return {0, 1, 2};
    case PixelFormat::BGR888:
      return {2, 1, 0};
    case PixelFormat::RGBA8888:
      return {0, 1, 2, 3};
    case PixelFormat::BGRA8888:
      return {2, 1, 0, 3};
    default:
      throw Error(Error::Code::UnsupportedFormat, "preprocess: unsupported output format");
  }
}

std::uint8_t roundByte(float value) {
  if (value <= 0.0f) {
    return 0;
  }
  if (value >= 255.0f) {
    return 255;
  }
  return static_cast<std::uint8_t>(value + 0.5f);
}

void requireFinite(float value, const char* what) {
    if (!std::isfinite(value)) {
      throw Error(Error::Code::InvalidArgument, std::string("preprocess: ") + what + " is not finite");
    }
}

}  // namespace

struct PreprocessPlan::Impl {
  PreprocessOptions options;
  ImageGeometry geometry;
  ImageOutputSpec output;

  PixelFormat sourceFormat = PixelFormat::Unknown;
  PixelFormat processingFormat = PixelFormat::Unknown;
  bool subsampled = false;
  std::int32_t inputWidth = 0;
  std::int32_t inputHeight = 0;
  Layout input;
  Layout target;

  BoxF roi;  // resolved crop, source coordinates
  std::int32_t realizedWidth = 0;
  std::int32_t realizedHeight = 0;
  std::int32_t padLeft = 0;
  std::int32_t padTop = 0;
  std::int32_t cropX0 = 0;
  std::int32_t cropY0 = 0;

  std::vector<std::int32_t> channelMap;  // direct path: dst channel <- src component
  bool direct = true;                    // resample writes straight into the output
  bool needsUnpremultiply = false;
  bool needsPremultiply = false;
  bool needsGray = false;
  bool needsFillScratch = false;         // Fill: realized image is bigger than the output
};

PreprocessPlan PreprocessPlan::compile(const ImageView& src, const PreprocessOptions& options) {
  const ViewCheck check = checkView(src);
  if (!check.ok()) {
    throw Error(Error::Code::InvalidArgument,
                std::string("preprocess: source view is invalid: ") + toString(check.issue));
  }
  if (!isSupported(src.format)) {
    throw Error(Error::Code::UnsupportedFormat, "preprocess: unsupported source format");
  }
  const PixelFormatInfo sourceInfo = ::nitro_onnx::vision::describe(src.format);
  const bool subsampled = isSubsampled(sourceInfo);
  if (subsampled) {
    if (!options.colorMatrix.has_value()) {
      throw Error(Error::Code::InvalidArgument,
                  "preprocess: a subsampled source needs an explicit colorMatrix "
                  "(BT601/BT709 x Limited/Full); there is no safe default");
    }
    if (src.planeCount != sourceInfo.planeCount) {
      throw Error(Error::Code::InvalidArgument, "preprocess: plane count disagrees with the format");
    }
    for (std::uint8_t plane = 0; plane < sourceInfo.planeCount; ++plane) {
      std::int32_t expectedWidth = 0;
      std::int32_t expectedHeight = 0;
      if (!planeExtent(sourceInfo, src.planes[0].width, src.planes[0].height, plane, &expectedWidth,
                       &expectedHeight) ||
          src.planes[plane].width != expectedWidth || src.planes[plane].height != expectedHeight) {
        throw Error(Error::Code::InvalidArgument,
                    "preprocess: plane extent disagrees with the subsampling of the format");
      }
    }
  } else if (src.planeCount != 1) {
    throw Error(Error::Code::UnsupportedOperation,
                "preprocess: a packed source must be a single-plane view");
  }
  if (options.outputWidth <= 0 || options.outputHeight <= 0) {
    throw Error(Error::Code::InvalidArgument, "preprocess: output extent must be positive");
  }
  // The value is written bytewise, so anything outside a pixel would wrap and
  // land on a different colour than the caller asked for.
  if (options.padValue < 0 || options.padValue > 255) {
    throw Error(Error::Code::InvalidArgument, "preprocess: padValue must be within 0..255");
  }

  auto impl = std::make_shared<Impl>();
  impl->options = options;
  impl->sourceFormat = src.format;
  impl->inputWidth = src.planes[0].width;
  impl->inputHeight = src.planes[0].height;
  impl->subsampled = subsampled;
  impl->processingFormat = subsampled ? PixelFormat::RGB888 : src.format;
  impl->input = layoutOf(impl->processingFormat);
  impl->target = layoutOf(options.outputFormat);

  const std::int32_t sourceChannels = impl->input.channels;
  const std::int32_t targetChannels = impl->target.channels;

  // ---- alpha rules ---------------------------------------------------------
  if (options.alphaMode == AlphaMode::Drop && targetChannels == 4) {
    throw Error(Error::Code::InvalidArgument,
                "preprocess: AlphaMode::Drop cannot write an alpha-bearing outputFormat");
  }
  if ((options.alphaMode == AlphaMode::Keep || options.alphaMode == AlphaMode::Premultiply) &&
      sourceChannels != 4) {
    throw Error(Error::Code::InvalidArgument,
                "preprocess: alphaMode needs a source with an alpha plane");
  }
  if (options.alphaMode == AlphaMode::Premultiply && targetChannels != 4) {
    throw Error(Error::Code::InvalidArgument,
                "preprocess: AlphaMode::Premultiply requires an alpha-bearing outputFormat");
  }
  if (options.alphaAssociation == AlphaAssociation::Premultiplied && sourceChannels != 4) {
    throw Error(Error::Code::InvalidArgument,
                "preprocess: Premultiplied association needs a source with an alpha plane");
  }

  // ---- normalisation ------------------------------------------------------
  const std::vector<float>& mean = options.normalize.meanNormalized;
  const std::vector<float>& stddev = options.normalize.stdNormalized;
  const bool wantsNormalize = !mean.empty() || !stddev.empty();
  if (wantsNormalize) {
    if (!std::isfinite(options.normalize.scale) || options.normalize.scale <= 0.0f) {
      throw Error(Error::Code::InvalidArgument, "preprocess: normalize scale must be positive and finite");
    }
    if (mean.size() != stddev.size() || mean.size() != static_cast<std::size_t>(targetChannels)) {
      char message[160];
      std::snprintf(message, sizeof(message),
                    "preprocess: meanNormalized/stdNormalized must both have %d entries, got %zu "
                    "mean and %zu std",
                    targetChannels, mean.size(), stddev.size());
      throw Error(Error::Code::InvalidArgument, message);
    }
    for (std::size_t c = 0; c < mean.size(); ++c) {
      if (!std::isfinite(mean[c]) || !std::isfinite(stddev[c]) || stddev[c] <= 0.0f) {
        throw Error(Error::Code::InvalidArgument,
                    "preprocess: mean must be finite and std positive and finite");
      }
    }
  }

  // ---- crop ---------------------------------------------------------------
  BoxF roi{0.0f, 0.0f, static_cast<float>(impl->inputWidth), static_cast<float>(impl->inputHeight)};
  if (options.crop.has_value()) {
    const BoxF crop = *options.crop;
    requireFinite(crop.x0, "crop x0");
    requireFinite(crop.x1, "crop x1");
    requireFinite(crop.y0, "crop y0");
    requireFinite(crop.y1, "crop y1");
    if (!(crop.x1 > crop.x0) || !(crop.y1 > crop.y0)) {
      throw Error(Error::Code::InvalidArgument, "preprocess: crop is empty or inverted");
    }
    roi.x0 = std::max(crop.x0, 0.0f);
    roi.y0 = std::max(crop.y0, 0.0f);
    roi.x1 = std::min(crop.x1, static_cast<float>(impl->inputWidth));
    roi.y1 = std::min(crop.y1, static_cast<float>(impl->inputHeight));
    if (!(roi.x1 > roi.x0) || !(roi.y1 > roi.y0)) {
      throw Error(Error::Code::InvalidArgument, "preprocess: crop lies outside the image");
    }
  }
  impl->roi = roi;

  const float roiWidth = roi.x1 - roi.x0;
  const float roiHeight = roi.y1 - roi.y0;
  const float outWidth = static_cast<float>(options.outputWidth);
  const float outHeight = static_cast<float>(options.outputHeight);

  float sx = 1.0f;
  float sy = 1.0f;
  float tx = 0.0f;
  float ty = 0.0f;

  switch (options.resizeMode) {
    case ResizeMode::Stretch: {
      sx = outWidth / roiWidth;
      sy = outHeight / roiHeight;
      tx = -roi.x0 * sx;
      ty = -roi.y0 * sy;
      impl->realizedWidth = options.outputWidth;
      impl->realizedHeight = options.outputHeight;
      impl->padLeft = impl->padTop = impl->cropX0 = impl->cropY0 = 0;
      break;
    }
    case ResizeMode::Fit: {
      const float scale = std::min(outWidth / roiWidth, outHeight / roiHeight);
      impl->realizedWidth = std::min(options.outputWidth, roundSize(static_cast<std::int32_t>(roiWidth), scale));
      impl->realizedHeight =
          std::min(options.outputHeight, roundSize(static_cast<std::int32_t>(roiHeight), scale));
      sx = static_cast<float>(impl->realizedWidth) / roiWidth;
      sy = static_cast<float>(impl->realizedHeight) / roiHeight;
      impl->padLeft = (options.outputWidth - impl->realizedWidth) / 2;
      impl->padTop = (options.outputHeight - impl->realizedHeight) / 2;
      tx = static_cast<float>(impl->padLeft) - roi.x0 * sx;
      ty = static_cast<float>(impl->padTop) - roi.y0 * sy;
      impl->cropX0 = impl->cropY0 = 0;
      break;
    }
    case ResizeMode::Fill: {
      const float scale = std::max(outWidth / roiWidth, outHeight / roiHeight);
      // The max() is not optional: rounding can land one pixel short of the
      // output extent, which would turn the centre crop into a 1px resample.
      impl->realizedWidth =
          std::max(options.outputWidth, roundSize(static_cast<std::int32_t>(roiWidth), scale));
      impl->realizedHeight =
          std::max(options.outputHeight, roundSize(static_cast<std::int32_t>(roiHeight), scale));
      sx = static_cast<float>(impl->realizedWidth) / roiWidth;
      sy = static_cast<float>(impl->realizedHeight) / roiHeight;
      impl->cropX0 = (impl->realizedWidth - options.outputWidth) / 2;
      impl->cropY0 = (impl->realizedHeight - options.outputHeight) / 2;
      tx = -static_cast<float>(impl->cropX0) - roi.x0 * sx;
      ty = -static_cast<float>(impl->cropY0) - roi.y0 * sy;
      impl->padLeft = impl->padTop = 0;
      break;
    }
  }

  impl->geometry = ImageGeometry::fromAffine(impl->inputWidth, impl->inputHeight,
                                             options.outputWidth, options.outputHeight, sx, sy, tx, ty);

  // ---- resampling feasibility ---------------------------------------------
  if (options.interpolation == Interpolation::Area) {
    if (static_cast<float>(impl->realizedWidth) > roiWidth ||
        static_cast<float>(impl->realizedHeight) > roiHeight) {
      throw Error(Error::Code::UnsupportedOperation,
                  "preprocess: Area is a downscaling filter; upscaling is rejected, not degraded");
    }
  }
  impl->needsFillScratch = options.resizeMode == ResizeMode::Fill &&
                           (impl->realizedWidth != options.outputWidth ||
                            impl->realizedHeight != options.outputHeight);

  // ---- output specification ------------------------------------------------
  impl->output.width = options.outputWidth;
  impl->output.height = options.outputHeight;
  impl->output.format = options.outputFormat;
  impl->output.planeCount = 1;
  impl->output.planeWidths[0] = options.outputWidth;
  impl->output.planeHeights[0] = options.outputHeight;
  impl->output.rowStrides[0] = alignUp(static_cast<std::size_t>(options.outputWidth) *
                                          static_cast<std::size_t>(targetChannels),
                                      kPlanAlignment);
  impl->output.dtype = core::DType::Float32;
  // The tensor is plain contiguous Float32, independent of the image stride
  // above: computing it from rowStrides[0] reported a quarter of the real size.
  const std::size_t elements = checkedMultiply(
      checkedMultiply(static_cast<std::size_t>(targetChannels),
                      static_cast<std::size_t>(options.outputWidth), "tensor width"),
      static_cast<std::size_t>(options.outputHeight), "tensor extent");
  impl->output.byteSize = checkedMultiply(elements, sizeof(float), "tensor byte size");
  if (options.layout == TensorLayout::NCHW) {
    impl->output.shape = {1, targetChannels, options.outputHeight, options.outputWidth};
  } else {
    impl->output.shape = {1, options.outputHeight, options.outputWidth, targetChannels};
  }

  // ---- pipeline shape ------------------------------------------------------
  impl->needsUnpremultiply =
      options.alphaAssociation == AlphaAssociation::Premultiplied && options.alphaMode == AlphaMode::Drop;
  impl->needsPremultiply = options.alphaMode == AlphaMode::Premultiply;
  impl->needsGray = impl->target.gray && !impl->input.gray;

  // Scratch is required when the pass after resampling must read channels the
  // output format no longer carries (alpha for unpremultiply) or the resample
  // source must stay colour to compute luma.
  impl->direct = !impl->needsUnpremultiply && !impl->needsGray;

  const std::vector<std::int32_t> semantics = storageOrder(options.outputFormat);
  impl->channelMap.resize(semantics.size());
  for (std::size_t i = 0; i < semantics.size(); ++i) {
    const std::int32_t semantic = semantics[i];
    impl->channelMap[i] = impl->input.gray ? 0 : impl->input.order[semantic];
  }

  PreprocessPlan plan;
  plan.impl_ = std::move(impl);
  return plan;
}

const ImageGeometry& PreprocessPlan::geometry() const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "preprocess: plan has not been compiled");
  }
  return impl_->geometry;
}

const ImageOutputSpec& PreprocessPlan::output() const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "preprocess: plan has not been compiled");
  }
  return impl_->output;
}

std::string PreprocessPlan::describe() const {
  if (impl_ == nullptr) {
    return "<uncompiled plan>";
  }
  char buffer[512];
  const float* forward = impl_->geometry.sourceToOutput();
  std::snprintf(buffer, sizeof(buffer),
                "%dx%d %s -> %dx%d %s | roi [%.1f %.1f %.1f %.1f] realized %dx%d pad (%d,%d) crop "
                "(%d,%d) | sx %.4f sy %.4f tx %.2f ty %.2f | %s",
                impl_->inputWidth, impl_->inputHeight, toString(impl_->sourceFormat),
                impl_->output.width, impl_->output.height, toString(impl_->output.format),
                impl_->roi.x0, impl_->roi.y0, impl_->roi.x1, impl_->roi.y1,
                impl_->realizedWidth, impl_->realizedHeight, impl_->padLeft, impl_->padTop,
                impl_->cropX0, impl_->cropY0, forward[0], forward[4], forward[2], forward[5],
                impl_->options.interpolation == Interpolation::Nearest
                    ? "nearest"
                    : (impl_->options.interpolation == Interpolation::Bilinear ? "bilinear" : "area"));
  return std::string(buffer);
}

namespace {

MutableImageView subView(const MutableImageView& base, std::int32_t x, std::int32_t y,
                         std::int32_t width, std::int32_t height) {
  MutableImageView view = base;
  auto& plane = view.planes[0];
  plane.data = base.planes[0].data + static_cast<std::size_t>(y) * base.planes[0].rowStride +
               static_cast<std::size_t>(x) * base.planes[0].pixelStride;
  plane.width = width;
  plane.height = height;
  return view;
}

// Letterbox bars are padded with the plan's pad value, in pixel space, before
// normalisation. It used to be a hard 0, which is not what a YOLO model was
// trained on: 114 shifts the border activations instead of producing the pixels
// the training pipeline produced.
void clearBuffer(const MutableImageView& view, std::uint8_t value) {
  auto& plane = view.planes[0];
  for (std::int32_t y = 0; y < plane.height; ++y) {
    std::memset(plane.data + static_cast<std::size_t>(y) * plane.rowStride, value, plane.rowStride);
  }
}

// Multiplies RGB by A/255 in place. Straight alpha becomes premultiplied.
void premultiplyInPlace(const MutableImageView& view, std::int32_t channels,
                        const Layout& layout) {
  auto& plane = view.planes[0];
  if (channels != 4) {
    return;
  }
  for (std::int32_t y = 0; y < plane.height; ++y) {
    std::uint8_t* row = plane.data + static_cast<std::size_t>(y) * plane.rowStride;
    for (std::int32_t x = 0; x < plane.width; ++x) {
      std::uint8_t* pixel = row + static_cast<std::size_t>(x) * channels;
      const float alpha = static_cast<float>(pixel[layout.order[3]]);
      for (std::int32_t semantic = 0; semantic < 3; ++semantic) {
        const std::int32_t component = layout.order[semantic];
        pixel[component] = roundByte(static_cast<float>(pixel[component]) * alpha / 255.0f);
      }
    }
  }
}

// Writes the region [offsetX, offsetX+width) x [offsetY, ...) of `sample` into
// the whole destination view, applying unpremultiply / luma / channel order.
void writeRegion(const ImageView& sample, std::int32_t offsetX, std::int32_t offsetY,
                 const MutableImageView& destination, const PreprocessPlan::Impl& impl) {
  const auto& samplePlane = sample.planes[0];
  const auto& dstPlane = destination.planes[0];
  const std::int32_t sourceChannels = impl.input.channels;
  const std::int32_t targetChannels = impl.target.channels;
  const std::vector<std::int32_t> semantics = storageOrder(impl.output.format);
  const Layout& input = impl.input;

  for (std::int32_t y = 0; y < dstPlane.height; ++y) {
    const std::uint8_t* sourceRow =
        samplePlane.data + static_cast<std::size_t>(offsetY + y) * samplePlane.rowStride;
    std::uint8_t* dstRow = dstPlane.data + static_cast<std::size_t>(y) * dstPlane.rowStride;
    for (std::int32_t x = 0; x < dstPlane.width; ++x) {
      const std::uint8_t* pixel =
          sourceRow + static_cast<std::size_t>(offsetX + x) * sourceChannels;
      float r = 0.0f;
      float g = 0.0f;
      float b = 0.0f;
      float a = 255.0f;
      if (input.gray) {
        r = g = b = static_cast<float>(pixel[0]);
      } else {
        r = static_cast<float>(pixel[input.order[0]]);
        g = static_cast<float>(pixel[input.order[1]]);
        b = static_cast<float>(pixel[input.order[2]]);
        if (sourceChannels == 4) {
          a = static_cast<float>(pixel[input.order[3]]);
        }
      }
      if (impl.needsUnpremultiply && sourceChannels == 4) {
        if (a <= 0.0f) {
          r = g = b = 0.0f;
        } else {
          r = r * 255.0f / a;
          g = g * 255.0f / a;
          b = b * 255.0f / a;
        }
      }
      std::uint8_t* out = dstRow + static_cast<std::size_t>(x) * targetChannels;
      if (impl.target.gray) {
        out[0] = roundByte(0.299f * r + 0.587f * g + 0.114f * b);
        continue;
      }
      for (std::int32_t i = 0; i < targetChannels; ++i) {
        const std::int32_t semantic = semantics[i];
        const float value = semantic == 0 ? r : (semantic == 1 ? g : (semantic == 2 ? b : a));
        out[i] = roundByte(value);
      }
    }
  }
}

}  // namespace

ImageBuffer PreprocessPlan::apply(const ImageView& src) const {
  const ImageOutputSpec& spec = output();
  ImageBuffer dst = ImageBuffer::alloc(spec.width, spec.height, spec.format);
  apply(src, dst);
  return dst;
}

void PreprocessPlan::apply(const ImageView& src, ImageBuffer& dst) const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "preprocess: plan has not been compiled");
  }
  const ViewCheck check = checkView(src);
  if (!check.ok()) {
    throw Error(Error::Code::InvalidArgument,
                std::string("preprocess: source view is invalid: ") + toString(check.issue));
  }
  const auto& sourcePlane = src.planes[0];
  if (src.format != impl_->sourceFormat || sourcePlane.width != impl_->inputWidth ||
      sourcePlane.height != impl_->inputHeight) {
    throw Error(Error::Code::InvalidArgument,
                "preprocess: the view's format or extent differs from what the plan was compiled for");
  }
  if (impl_->subsampled) {
    const PixelFormatInfo info = ::nitro_onnx::vision::describe(src.format);
    if (src.planeCount != info.planeCount) {
      throw Error(Error::Code::InvalidArgument, "preprocess: plane count disagrees with the format");
    }
    for (std::uint8_t plane = 0; plane < info.planeCount; ++plane) {
      std::int32_t expectedWidth = 0;
      std::int32_t expectedHeight = 0;
      if (!planeExtent(info, impl_->inputWidth, impl_->inputHeight, plane, &expectedWidth,
                       &expectedHeight) ||
          src.planes[plane].width != expectedWidth || src.planes[plane].height != expectedHeight) {
        throw Error(Error::Code::InvalidArgument,
                    "preprocess: plane extent disagrees with the subsampling of the format");
      }
    }
  }
  if (dst.empty() || dst.format() != impl_->output.format ||
      dst.width() != impl_->output.width || dst.height() != impl_->output.height) {
    throw Error(Error::Code::InvalidArgument,
                "preprocess: destination extent, format or plane layout disagrees with output()");
  }

  const MutableImageView outView = dst.mutableView();
  if (impl_->subsampled) {
    // Colour conversion happens at full resolution before the resize: resampling
    // three planes with different extents would bake chroma subsampling into the
    // interpolation weights.
    ImageBuffer converted =
        ImageBuffer::alloc(impl_->inputWidth, impl_->inputHeight, PixelFormat::RGB888);
    internal::convertYuvToRgb(src, *impl_->options.colorMatrix, converted.mutableView());
    render(converted.view(), outView);
  } else {
    render(src, outView);
  }
}

void PreprocessPlan::render(const ImageView& src, const MutableImageView& outView) const {
  clearBuffer(outView, static_cast<std::uint8_t>(impl_->options.padValue));

  const std::int32_t realizedWidth = impl_->realizedWidth;
  const std::int32_t realizedHeight = impl_->realizedHeight;
  const bool fill = impl_->options.resizeMode == ResizeMode::Fill;
  const bool fit = impl_->options.resizeMode == ResizeMode::Fit;

  // Direct means the resample kernel writes the final channel layout straight
  // into the destination; otherwise alpha or luma is needed after the kernel
  // and the pixels go through a scratch image first.
  const bool direct = impl_->direct;
  const std::int32_t sampleChannels = direct ? impl_->target.channels : impl_->input.channels;

  // A scratch image is required whenever the resample output layout differs
  // from the pixels the kernel must sample (Fill: bigger realized extent;
  // non-direct: source channel count).
  const bool scratchNeeded = !direct || fill;
  ImageBuffer scratch;
  MutableImageView sampleView;
  if (scratchNeeded) {
    scratch = ImageBuffer::alloc(realizedWidth, realizedHeight,
                                 direct ? impl_->output.format : impl_->processingFormat);
    sampleView = scratch.mutableView();
  } else if (fit) {
    sampleView = subView(outView, impl_->padLeft, impl_->padTop, realizedWidth, realizedHeight);
  } else {
    sampleView = outView;
  }

  std::vector<std::int32_t> identity;
  const std::int32_t* channelMap = nullptr;
  if (direct) {
    channelMap = impl_->channelMap.data();
  } else {
    identity.resize(static_cast<std::size_t>(sampleChannels));
    for (std::int32_t c = 0; c < sampleChannels; ++c) {
      identity[c] = c;
    }
    channelMap = identity.data();
  }

  internal::ResampleSpec spec;
  spec.sourceRoi = impl_->roi;
  spec.destinationWidth = realizedWidth;
  spec.destinationHeight = realizedHeight;
  spec.sourceChannels = impl_->input.channels;
  spec.destinationChannels = sampleChannels;
  spec.channelMap = channelMap;
  spec.interpolation = impl_->options.interpolation;
  spec.borderMode = internal::BorderMode::Clamp;

  internal::resample(src, spec, sampleView);

  if (!direct) {
    // Where the finished pixels land: Fill crops the scratch, Fit offsets into
    // the padding, Stretch is the whole output.
    MutableImageView region = outView;
    std::int32_t offsetX = 0;
    std::int32_t offsetY = 0;
    if (fill) {
      offsetX = impl_->cropX0;
      offsetY = impl_->cropY0;
    } else if (fit) {
      region = subView(outView, impl_->padLeft, impl_->padTop, realizedWidth, realizedHeight);
      offsetX = 0;
      offsetY = 0;
    }
    writeRegion(scratch.view(), offsetX, offsetY, region, *impl_);
  } else if (fill) {
    const ImageView scratchView = scratch.view();
    const auto& plane = scratchView.planes[0];
    for (std::int32_t y = 0; y < impl_->output.height; ++y) {
      const std::uint8_t* sourceRow =
          plane.data + static_cast<std::size_t>(impl_->cropY0 + y) * plane.rowStride +
          static_cast<std::size_t>(impl_->cropX0) * plane.pixelStride;
      std::uint8_t* dstRow =
          outView.planes[0].data + static_cast<std::size_t>(y) * outView.planes[0].rowStride;
      std::memcpy(dstRow, sourceRow,
                  static_cast<std::size_t>(impl_->output.width) * impl_->target.channels);
    }
  }

  if (impl_->needsPremultiply && direct) {
    premultiplyInPlace(outView, sampleChannels, impl_->target);
  }
}

TensorBuffer PreprocessPlan::applyToTensor(const ImageView& src) const {
  const ImageOutputSpec& spec = output();
  TensorBuffer tensor = TensorBuffer::alloc(spec.shape, core::DType::Float32);
  applyToTensor(src, tensor);
  return tensor;
}

void PreprocessPlan::applyToTensor(const ImageView& src, TensorBuffer& dst) const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "preprocess: plan has not been compiled");
  }
  const ImageOutputSpec& spec = output();
  if (dst.empty() || dst.shape() != spec.shape || dst.dtype() != core::DType::Float32) {
    // Both sides in the message: "does not match output()" makes the caller
    // read output() themselves, and the mismatch is usually a stale spec.
    auto describe = [](const std::vector<std::int64_t>& shape) {
      std::string out = "[";
      for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
          out += ",";
        }
        out += std::to_string(shape[i]);
      }
      out += "]";
      return out;
    };
    throw Error(Error::Code::InvalidArgument,
                "preprocess: dst " + describe(dst.shape()) + " " + core::toString(dst.dtype()) +
                    " disagrees with output() " + describe(spec.shape) + " " +
                    core::toString(core::DType::Float32));
  }

  // Fused path (P2-C1): one traversal from source pixels to Float32, no 8-bit
  // intermediate and no second pass. Eligible only when the pixel pipeline is a
  // pure sample + channel map + normalise: subsampled sources, alpha conversion
  // and luma derivation keep the two-stage path until their fused form is
  // defined.
  // Subsampled sources joined the fused path in P2-C2: chroma is sampled at its
  // own coordinate instead of being upsampled into a full-resolution RGB plane.
  // Area over subsampled data has no defined chroma footprint, so it stays on
  // the two-stage path.
  const bool areaOverSubsampled =
      impl_->subsampled && impl_->options.interpolation == Interpolation::Area;
  if (impl_->direct && !impl_->needsPremultiply && !impl_->needsUnpremultiply &&
      !impl_->needsGray && impl_->input.channels <= 4 && !areaOverSubsampled) {
    internal::FusedSpec fused;
    fused.sourceFormat = impl_->sourceFormat;
    fused.sourceChannels = impl_->input.channels;
    fused.outputChannels = impl_->target.channels;
    for (std::int32_t c = 0; c < fused.outputChannels; ++c) {
      fused.channelMap[c] = impl_->channelMap[static_cast<std::size_t>(c)];
    }
    if (impl_->subsampled) {
      fused.yuv = true;
      fused.yuvCoefficients = internal::yuvCoefficientsFor(*impl_->options.colorMatrix);
      switch (impl_->sourceFormat) {
        case PixelFormat::I420:
          fused.lumaPlane = 0;
          fused.uPlane = 1;
          fused.uComponent = 0;
          fused.vPlane = 2;
          fused.vComponent = 0;
          break;
        case PixelFormat::NV12:
          fused.lumaPlane = 0;
          fused.uPlane = 1;
          fused.uComponent = 0;
          fused.vPlane = 1;
          fused.vComponent = 1;
          break;
        case PixelFormat::NV21:
          fused.lumaPlane = 0;
          fused.uPlane = 1;
          fused.uComponent = 1;
          fused.vPlane = 1;
          fused.vComponent = 0;
          break;
        default:
          throw Error(Error::Code::UnsupportedFormat,
                      "preprocess: fused path reached an unsupported subsampled format");
      }
      // Left-aligned horizontally, mid-way vertically (§8.3). Vertical siting
      // has no platform variance in 4:2:0; the horizontal default is the one
      // the P1 conversion assumed and will be overridden by attachments (§8.3).
      fused.chromaDeltaX = 0.0f;
      fused.chromaDeltaY = 0.5f;
    }
    fused.roi = impl_->roi;
    fused.mode = impl_->options.resizeMode;
    fused.realizedWidth = impl_->realizedWidth;
    fused.realizedHeight = impl_->realizedHeight;
    fused.padPixel = static_cast<float>(impl_->options.padValue);
    fused.padLeft = impl_->padLeft;
    fused.padTop = impl_->padTop;
    fused.cropX0 = impl_->cropX0;
    fused.cropY0 = impl_->cropY0;
    fused.outputWidth = spec.width;
    fused.outputHeight = spec.height;
    fused.interpolation = impl_->options.interpolation;
    fused.layout = impl_->options.layout;
    fused.normalise = !impl_->options.normalize.meanNormalized.empty();
    fused.scale = impl_->options.normalize.scale;
    for (std::int32_t c = 0; c < fused.outputChannels; ++c) {
      fused.mean[static_cast<std::size_t>(c)] =
          fused.normalise ? impl_->options.normalize.meanNormalized[static_cast<std::size_t>(c)]
                          : 0.0f;
      fused.stddev[static_cast<std::size_t>(c)] =
          fused.normalise ? impl_->options.normalize.stdNormalized[static_cast<std::size_t>(c)]
                          : 1.0f;
    }
    internal::applyFused(src, fused, dst);
    return;
  }

  // The 8-bit stage is materialised first: the conversion below is the only
  // place that knows about layout and normalisation, so there is exactly one
  // implementation of the pixel pipeline.
  ImageBuffer image = ImageBuffer::alloc(spec.width, spec.height, spec.format);
  apply(src, image);

  const ImageView imageView = image.view();
  const auto& plane = imageView.planes[0];
  const std::int32_t channels = impl_->target.channels;
  const std::int32_t width = spec.width;
  const std::int32_t height = spec.height;
  const bool nchw = impl_->options.layout == TensorLayout::NCHW;
  const bool normalised = !impl_->options.normalize.meanNormalized.empty();
  const float scale = impl_->options.normalize.scale;
  const float* mean =
      normalised ? impl_->options.normalize.meanNormalized.data() : nullptr;
  const float* stddev =
      normalised ? impl_->options.normalize.stdNormalized.data() : nullptr;
  float* output = static_cast<float*>(dst.mutableData());

  auto convertRows = [&](std::int32_t y) {
    const std::uint8_t* row = plane.data + static_cast<std::size_t>(y) * plane.rowStride;
    for (std::int32_t x = 0; x < width; ++x) {
      const std::uint8_t* pixel = row + static_cast<std::size_t>(x) * channels;
      for (std::int32_t c = 0; c < channels; ++c) {
        float value = static_cast<float>(pixel[c]) * scale;
        if (normalised) {
          value = (value - mean[c]) / stddev[c];
        }
        const std::size_t index =
            nchw ? (static_cast<std::size_t>(c) * height + y) * width + x
                 : (static_cast<std::size_t>(y) * width + x) * channels + c;
        output[index] = value;
      }
    }
  };
  const std::size_t chunk = internal::resampleRowChunk(width, channels);
  core::parallelFor(0, static_cast<std::size_t>(height), chunk, convertRows);
}

}  // namespace nitro_onnx::vision
