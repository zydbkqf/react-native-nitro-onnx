#include "internal/scalar_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "nitro_onnx/vision/error.hpp"

// The canonical scalar reference. Plain loops, no taps tables, no vectorisation,
// no shared helpers with the production kernels: every decision (coordinate
// mapping, chroma offsets, clamp order, rounding) lives here, so the oracle
// cannot drift when a production kernel is optimised.

namespace nitro_onnx::vision::internal {
namespace {

struct Rgb {
  float r = 0.0f;
  float g = 0.0f;
  float b = 0.0f;
};

struct YuvCoefficients {
  float rFromV;
  float gFromV;
  float gFromU;
  float bFromU;
  bool limited;
};

YuvCoefficients coefficientsFor(const ReferenceYuvInfo& info) {
  if (info.space == ColorSpace::BT601) {
    return info.range == ColorRange::Limited ? YuvCoefficients{1.596f, -0.813f, -0.391f, 2.018f, true}
                                             : YuvCoefficients{1.402f, -0.714f, -0.344f, 1.772f, false};
  }
  return info.range == ColorRange::Limited ? YuvCoefficients{1.793f, -0.534f, -0.213f, 2.112f, true}
                                           : YuvCoefficients{1.5708f, -0.4665f, -0.1873f, 1.8556f, false};
}

float clampTo(float value, float low, float high) {
  return value < low ? low : (value > high ? high : value);
}

float readSample(const ImagePlaneT<const std::uint8_t>& plane, std::int32_t x, std::int32_t y,
                 std::int32_t componentOffset) {
  return static_cast<float>(
      plane.data[static_cast<std::size_t>(y) * plane.rowStride +
                 static_cast<std::size_t>(x) * plane.pixelStride +
                 static_cast<std::size_t>(componentOffset)]);
}

// Bilinear fetch in pixel-centre coordinates: x is the position of the sample,
// so an integer x lands exactly on a pixel centre.
float bilinear(const ImagePlaneT<const std::uint8_t>& plane, std::int32_t componentOffset, float x,
               float y) {
  const float sampleX = x - 0.5f;
  const float sampleY = y - 0.5f;
  const std::int32_t baseX = static_cast<std::int32_t>(std::floor(sampleX));
  const std::int32_t baseY = static_cast<std::int32_t>(std::floor(sampleY));
  const float fx = sampleX - static_cast<float>(baseX);
  const float fy = sampleY - static_cast<float>(baseY);

  const std::int32_t maxX = plane.width - 1;
  const std::int32_t maxY = plane.height - 1;
  const std::int32_t x0 = std::clamp(baseX, 0, maxX);
  const std::int32_t x1 = std::clamp(baseX + 1, 0, maxX);
  const std::int32_t y0 = std::clamp(baseY, 0, maxY);
  const std::int32_t y1 = std::clamp(baseY + 1, 0, maxY);

  const float top = readSample(plane, x0, y0, componentOffset) * (1.0f - fx) +
                    readSample(plane, x1, y0, componentOffset) * fx;
  const float bottom = readSample(plane, x0, y1, componentOffset) * (1.0f - fx) +
                       readSample(plane, x1, y1, componentOffset) * fx;
  return top * (1.0f - fy) + bottom * fy;
}

float nearest(const ImagePlaneT<const std::uint8_t>& plane, std::int32_t componentOffset, float x,
              float y) {
  const std::int32_t px = std::clamp(static_cast<std::int32_t>(std::floor(x)),
                                     0, plane.width - 1);
  const std::int32_t py = std::clamp(static_cast<std::int32_t>(std::floor(y)),
                                     0, plane.height - 1);
  return readSample(plane, px, py, componentOffset);
}

float fetch(const ImagePlaneT<const std::uint8_t>& plane, std::int32_t componentOffset, float x,
            float y, Interpolation interpolation) {
  return interpolation == Interpolation::Nearest ? nearest(plane, componentOffset, x, y)
                                                 : bilinear(plane, componentOffset, x, y);
}

struct Layout {
  float originX = 0.0f;
  float originY = 0.0f;
  float scaleX = 1.0f;
  float scaleY = 1.0f;
};

Layout resolveLayout(const ReferenceOptions& options, std::int32_t sourceWidth,
                     std::int32_t sourceHeight) {
  const float roiWidth = options.roi.x1 - options.roi.x0;
  const float roiHeight = options.roi.y1 - options.roi.y0;
  Layout layout;
  layout.originX = options.roi.x0;
  layout.originY = options.roi.y0;
  layout.scaleX = roiWidth / static_cast<float>(options.outputWidth);
  layout.scaleY = roiHeight / static_cast<float>(options.outputHeight);
  (void)sourceWidth;
  (void)sourceHeight;
  return layout;
}

int channelOffsetFor(PixelFormat format, int semantic) {
  switch (format) {
    case PixelFormat::RGB888:
    case PixelFormat::RGBA8888:
      return semantic;
    case PixelFormat::BGR888:
    case PixelFormat::BGRA8888:
      return 2 - semantic;
    case PixelFormat::Gray8:
      return 0;
    default:
      return -1;
  }
}

void validate(const ImageView& src, const ReferenceOptions& options) {
  if (!(options.outputWidth > 0) || !(options.outputHeight > 0)) {
    throw Error(Error::Code::InvalidArgument, "reference: non-positive output extent");
  }
  if (!(options.roi.x1 > options.roi.x0) || !(options.roi.y1 > options.roi.y0)) {
    throw Error(Error::Code::InvalidArgument, "reference: empty roi");
  }
  if (options.roi.x0 < 0.0f || options.roi.y0 < 0.0f ||
      options.roi.x1 > static_cast<float>(src.planes[0].width) ||
      options.roi.y1 > static_cast<float>(src.planes[0].height)) {
    throw Error(Error::Code::InvalidArgument, "reference: roi leaves the image");
  }
  const PixelFormatInfo info = describe(src.format);
  if (info.planeCount == 0) {
    throw Error(Error::Code::InvalidArgument, "reference: unsupported source format");
  }
  if (isSubsampled(info) && !options.hasYuv) {
    throw Error(Error::Code::InvalidArgument, "reference: subsampled source needs YUV info");
  }
  if (isSubsampled(info) && options.interpolation == Interpolation::Area) {
    throw Error(Error::Code::UnsupportedOperation,
                "reference: area over a subsampled source has no defined semantics yet");
  }
  if (options.interpolation == Interpolation::Area) {
    const float scaleX = (options.roi.x1 - options.roi.x0) / options.outputWidth;
    const float scaleY = (options.roi.y1 - options.roi.y0) / options.outputHeight;
    if (scaleX < 1.0f || scaleY < 1.0f) {
      throw Error(Error::Code::UnsupportedOperation, "reference: area upsampling");
    }
  }
}

Rgb samplePacked(const ImageView& src, PixelFormat format, float x, float y,
                 Interpolation interpolation) {
  const auto& plane = src.planes[0];
  Rgb rgb;
  rgb.r = fetch(plane, channelOffsetFor(format, 0), x, y, interpolation);
  rgb.g = fetch(plane, channelOffsetFor(format, 1), x, y, interpolation);
  rgb.b = fetch(plane, channelOffsetFor(format, 2), x, y, interpolation);
  return rgb;
}

Rgb sampleYuv(const ImageView& src, const ReferenceYuvInfo& info, float dx, float dy, float x,
              float y, Interpolation interpolation) {
  const auto& luma = src.planes[0];
  const float lumaValue = fetch(luma, 0, x, y, interpolation);

  const float chromaX = (x - dx) / 2.0f;
  const float chromaY = (y - dy) / 2.0f;

  float u = 128.0f;
  float v = 128.0f;
  if (src.format == PixelFormat::I420) {
    u = fetch(src.planes[1], 0, chromaX, chromaY, interpolation);
    v = fetch(src.planes[2], 0, chromaX, chromaY, interpolation);
  } else {
    // NV12 stores U then V in the pair; NV21 stores V then U.
    const int uOffset = src.format == PixelFormat::NV12 ? 0 : 1;
    const int vOffset = src.format == PixelFormat::NV12 ? 1 : 0;
    u = fetch(src.planes[1], uOffset, chromaX, chromaY, interpolation);
    v = fetch(src.planes[1], vOffset, chromaX, chromaY, interpolation);
  }

  const YuvCoefficients coefficients = coefficientsFor(info);
  float base = lumaValue;
  if (coefficients.limited) {
    base = std::max(0.0f, lumaValue - 16.0f) * (255.0f / 219.0f);
  }
  const float uCentred = u - 128.0f;
  const float vCentred = v - 128.0f;

  Rgb rgb;
  rgb.r = base + coefficients.rFromV * vCentred;
  rgb.g = base + coefficients.gFromV * vCentred + coefficients.gFromU * uCentred;
  rgb.b = base + coefficients.bFromU * uCentred;
  return rgb;
}

// Box average of the output pixel's footprint. Fractional coverage, matching the
// production Area kernel's definition, but computed independently.
Rgb areaPacked(const ImageView& src, PixelFormat format, const Layout& layout,
               std::int32_t column, std::int32_t row) {
  const auto& plane = src.planes[0];
  const float leftRaw = layout.originX + static_cast<float>(column) * layout.scaleX;
  const float rightRaw = layout.originX + static_cast<float>(column + 1) * layout.scaleX;
  const float topRaw = layout.originY + static_cast<float>(row) * layout.scaleY;
  const float bottomRaw = layout.originY + static_cast<float>(row + 1) * layout.scaleY;

  const float left = std::max(leftRaw, 0.0f);
  const float right = std::min(rightRaw, static_cast<float>(plane.width));
  const float top = std::max(topRaw, 0.0f);
  const float bottom = std::min(bottomRaw, static_cast<float>(plane.height));

  float sums[3] = {0.0f, 0.0f, 0.0f};
  float total = 0.0f;
  if (right > left && bottom > top) {
    for (std::int32_t py = static_cast<std::int32_t>(std::floor(top));
         py <= static_cast<std::int32_t>(std::ceil(bottom)) - 1; ++py) {
      if (py < 0 || py >= plane.height) {
        continue;
      }
      const float yOverlap =
          std::min(bottom, static_cast<float>(py + 1)) - std::max(top, static_cast<float>(py));
      if (!(yOverlap > 0.0f)) {
        continue;
      }
      for (std::int32_t px = static_cast<std::int32_t>(std::floor(left));
           px <= static_cast<std::int32_t>(std::ceil(right)) - 1; ++px) {
        if (px < 0 || px >= plane.width) {
          continue;
        }
        const float xOverlap =
            std::min(right, static_cast<float>(px + 1)) - std::max(left, static_cast<float>(px));
        if (!(xOverlap > 0.0f)) {
          continue;
        }
        const float weight = xOverlap * yOverlap;
        for (int c = 0; c < 3; ++c) {
          sums[c] += weight * readSample(plane, px, py, channelOffsetFor(format, c));
        }
        total += weight;
      }
    }
  }

  if (!(total > 0.0f)) {
    // Footprint outside the source: clamp to the nearest edge sample, which is
    // what a clamp border mode means.
    const float x = std::clamp(leftRaw + layout.scaleX * 0.5f, 0.0f,
                               static_cast<float>(plane.width));
    const float y = std::clamp(topRaw + layout.scaleY * 0.5f, 0.0f,
                               static_cast<float>(plane.height));
    return samplePacked(src, format, x, y, Interpolation::Nearest);
  }

  Rgb rgb;
  rgb.r = sums[0] / total;
  rgb.g = sums[1] / total;
  rgb.b = sums[2] / total;
  return rgb;
}

}  // namespace

void referenceChromaOffsets(PixelFormat format, ChromaSiting siting, float* dx, float* dy) {
  float horizontal = siting == ChromaSiting::Centered ? 0.5f : 0.0f;
  float vertical = 0.5f;
  switch (format) {
    case PixelFormat::I420:
    case PixelFormat::NV12:
    case PixelFormat::NV21:
      break;  // 4:2:0: horizontal offset from the siting, vertical always mid-way
    default:
      horizontal = 0.0f;
      vertical = 0.0f;
      break;
  }
  if (dx != nullptr) {
    *dx = horizontal;
  }
  if (dy != nullptr) {
    *dy = vertical;
  }
}

TensorBuffer referenceToTensor(const ImageView& src, const ReferenceOptions& options) {
  validate(src, options);
  const PixelFormatInfo info = describe(src.format);
  const bool yuv = isSubsampled(info);
  const Layout layout = resolveLayout(options, src.planes[0].width, src.planes[0].height);

  float dx = 0.0f;
  float dy = 0.0f;
  if (yuv) {
    referenceChromaOffsets(src.format, options.yuv.siting, &dx, &dy);
  }

  const std::int32_t width = options.outputWidth;
  const std::int32_t height = options.outputHeight;
  const bool nchw = options.layout == TensorLayout::NCHW;
  std::vector<std::int64_t> shape =
      nchw ? std::vector<std::int64_t>{1, 3, height, width}
           : std::vector<std::int64_t>{1, height, width, 3};
  TensorBuffer tensor = TensorBuffer::alloc(shape, core::DType::Float32);
  float* output = static_cast<float*>(tensor.mutableData());

  for (std::int32_t row = 0; row < height; ++row) {
    const float lumaY = layout.originY + (static_cast<float>(row) + 0.5f) * layout.scaleY;
    for (std::int32_t column = 0; column < width; ++column) {
      Rgb rgb;
      if (options.interpolation == Interpolation::Area) {
        rgb = areaPacked(src, src.format, layout, column, row);
      } else {
        const float lumaX =
            layout.originX + (static_cast<float>(column) + 0.5f) * layout.scaleX;
        rgb = yuv ? sampleYuv(src, options.yuv, dx, dy, lumaX, lumaY, options.interpolation)
                  : samplePacked(src, src.format, lumaX, lumaY, options.interpolation);
      }

      const float channels[3] = {rgb.r, rgb.g, rgb.b};
      for (int c = 0; c < 3; ++c) {
        // The plan clamps the sampled value to the 8-bit range before it
        // reaches the tensor; the reference does the same so a NaN or a
        // negative overshoot from the colour matrix cannot leak into the
        // comparison.
        float value = clampTo(channels[c], 0.0f, 255.0f) * options.scale;
        if (options.normalise) {
          value = (value - options.mean[c]) / options.stddev[c];
        }
        const std::size_t index =
            nchw ? (static_cast<std::size_t>(c) * height + row) * width + column
                 : (static_cast<std::size_t>(row) * width + column) * 3 + c;
        output[index] = value;
      }
    }
  }
  return tensor;
}

}  // namespace nitro_onnx::vision::internal
