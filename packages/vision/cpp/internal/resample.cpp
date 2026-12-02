#include "internal/resample.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "nitro_onnx/core/parallel.hpp"
#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision::internal {
namespace {

constexpr std::size_t kRowChunkBytes = 64 * 1024;

struct Tap {
  std::int32_t index = 0;
  float weight = 0.0f;
};

// One axis of the separable filter: a tap list per destination coordinate.
// Keeping this as flat arrays avoids one heap allocation per pixel, which
// matters as soon as the plan is applied to a video stream.
class Axis {
public:
  void buildNearest(std::int32_t destinationCount, std::int32_t sourceExtent, float origin,
                    float scale) {
    offsets_.reserve(static_cast<std::size_t>(destinationCount) + 1);
    taps_.reserve(static_cast<std::size_t>(destinationCount));
    offsets_.push_back(0);
    for (std::int32_t i = 0; i < destinationCount; ++i) {
      const float coordinate = origin + (static_cast<float>(i) + 0.5f) * scale;
      taps_.push_back({clamp(static_cast<std::int32_t>(std::floor(coordinate)), sourceExtent), 1.0f});
      offsets_.push_back(taps_.size());
    }
  }

  void buildBilinear(std::int32_t destinationCount, std::int32_t sourceExtent, float origin,
                     float scale) {
    offsets_.reserve(static_cast<std::size_t>(destinationCount) + 1);
    taps_.reserve(static_cast<std::size_t>(destinationCount) * 2);
    offsets_.push_back(0);
    for (std::int32_t i = 0; i < destinationCount; ++i) {
      const float sample = origin + (static_cast<float>(i) + 0.5f) * scale - 0.5f;
      const std::int32_t base = static_cast<std::int32_t>(std::floor(sample));
      const float fraction = sample - static_cast<float>(base);
      const std::int32_t lower = clamp(base, sourceExtent);
      const std::int32_t upper = clamp(base + 1, sourceExtent);
      if (lower == upper) {
        taps_.push_back({lower, 1.0f});
      } else {
        taps_.push_back({lower, 1.0f - fraction});
        taps_.push_back({upper, fraction});
      }
      offsets_.push_back(taps_.size());
    }
  }

  // Box filter with fractional coverage. The caller guarantees scale >= 1
  // (downscaling); an upscaling Area request is rejected at compile time.
  void buildArea(std::int32_t destinationCount, std::int32_t sourceExtent, float origin,
                 float scale) {
    offsets_.reserve(static_cast<std::size_t>(destinationCount) + 1);
    taps_.reserve(static_cast<std::size_t>(destinationCount) * 3);
    offsets_.push_back(0);
    for (std::int32_t i = 0; i < destinationCount; ++i) {
      float left = origin + static_cast<float>(i) * scale;
      float right = origin + static_cast<float>(i + 1) * scale;
      left = std::max(left, 0.0f);
      right = std::min(right, static_cast<float>(sourceExtent));
      if (!(right > left)) {
        taps_.push_back({clamp(static_cast<std::int32_t>(std::floor(left)), sourceExtent), 1.0f});
        offsets_.push_back(taps_.size());
        continue;
      }
      const float total = right - left;
      std::int32_t first = static_cast<std::int32_t>(std::floor(left));
      const std::int32_t last = static_cast<std::int32_t>(std::ceil(right)) - 1;
      for (std::int32_t j = first; j <= last; ++j) {
        if (j < 0 || j >= sourceExtent) {
          continue;
        }
        const float overlap =
            std::min(right, static_cast<float>(j + 1)) - std::max(left, static_cast<float>(j));
        if (overlap > 0.0f) {
          taps_.push_back({j, overlap / total});
        }
      }
      offsets_.push_back(taps_.size());
    }
  }

  const Tap* begin(std::int32_t i) const { return taps_.data() + offsets_[i]; }
  const Tap* end(std::int32_t i) const { return taps_.data() + offsets_[i + 1]; }

private:
  static std::int32_t clamp(std::int32_t value, std::int32_t extent) {
    if (value < 0) {
      return 0;
    }
    if (value > extent - 1) {
      return extent - 1;
    }
    return value;
  }

  std::vector<Tap> taps_;
  std::vector<std::size_t> offsets_;
};

struct Geometry {
  float originX = 0.0f;
  float originY = 0.0f;
  float scaleX = 1.0f;  // source pixels per destination pixel
  float scaleY = 1.0f;
};

Geometry derive(const ResampleSpec& spec) {
  const float roiWidth = spec.sourceRoi.x1 - spec.sourceRoi.x0;
  const float roiHeight = spec.sourceRoi.y1 - spec.sourceRoi.y0;
  Geometry geometry;
  geometry.originX = spec.sourceRoi.x0;
  geometry.originY = spec.sourceRoi.y0;
  geometry.scaleX = roiWidth / static_cast<float>(spec.destinationWidth);
  geometry.scaleY = roiHeight / static_cast<float>(spec.destinationHeight);
  return geometry;
}

void validate(const ImageView& src, const ResampleSpec& spec, const MutableImageView& dst) {
  if (src.planeCount != 1 || dst.planeCount != 1) {
    throw Error(Error::Code::UnsupportedOperation, "resample: P1 samples a single-plane view");
  }
  const auto& srcPlane = src.planes[0];
  const auto& dstPlane = dst.planes[0];
  if (srcPlane.data == nullptr || dstPlane.data == nullptr) {
    throw Error(Error::Code::InvalidArgument, "resample: null pixel pointer");
  }
  if (!(spec.sourceRoi.x1 > spec.sourceRoi.x0) || !(spec.sourceRoi.y1 > spec.sourceRoi.y0)) {
    throw Error(Error::Code::InvalidArgument, "resample: empty source region");
  }
  if (spec.sourceRoi.x0 < 0.0f || spec.sourceRoi.y0 < 0.0f ||
      spec.sourceRoi.x1 > static_cast<float>(srcPlane.width) ||
      spec.sourceRoi.y1 > static_cast<float>(srcPlane.height)) {
    throw Error(Error::Code::InvalidArgument, "resample: source region leaves the image");
  }
  if (dstPlane.width != spec.destinationWidth || dstPlane.height != spec.destinationHeight) {
    throw Error(Error::Code::InvalidArgument,
                "resample: destination view extent disagrees with the plan");
  }
  if (spec.destinationChannels <= 0 || spec.destinationChannels > 4 || spec.channelMap == nullptr) {
    throw Error(Error::Code::InvalidArgument, "resample: missing channel map");
  }
  for (std::int32_t c = 0; c < spec.destinationChannels; ++c) {
    if (spec.channelMap[c] < 0 || spec.channelMap[c] >= spec.sourceChannels) {
      throw Error(Error::Code::InvalidArgument, "resample: channel map out of range");
    }
  }
  if (spec.interpolation == Interpolation::Area) {
    const float scaleX = (spec.sourceRoi.x1 - spec.sourceRoi.x0) / spec.destinationWidth;
    const float scaleY = (spec.sourceRoi.y1 - spec.sourceRoi.y0) / spec.destinationHeight;
    if (scaleX < 1.0f || scaleY < 1.0f) {
      throw Error(Error::Code::UnsupportedOperation,
                  "resample: Area upsampling is not supported in P1");
    }
  }
}

}  // namespace

std::size_t resampleRowChunk(std::int32_t destinationWidth, std::int32_t destinationChannels) {
  if (destinationWidth <= 0 || destinationChannels <= 0) {
    return 1;
  }
  const std::size_t rowBytes =
      static_cast<std::size_t>(destinationWidth) * static_cast<std::size_t>(destinationChannels);
  const std::size_t rows = kRowChunkBytes / std::max<std::size_t>(1, rowBytes);
  return std::max<std::size_t>(1, rows);
}

void resample(const ImageView& src, const ResampleSpec& spec, const MutableImageView& dst) {
  validate(src, spec, dst);

  const Geometry geometry = derive(spec);
  const auto& srcPlane = src.planes[0];
  const auto& dstPlane = dst.planes[0];
  const std::int32_t sourceWidth = srcPlane.width;
  const std::int32_t sourceHeight = srcPlane.height;

  Axis columns;
  switch (spec.interpolation) {
    case Interpolation::Nearest:
      columns.buildNearest(spec.destinationWidth, sourceWidth, geometry.originX, geometry.scaleX);
      break;
    case Interpolation::Bilinear:
      columns.buildBilinear(spec.destinationWidth, sourceWidth, geometry.originX, geometry.scaleX);
      break;
    case Interpolation::Area:
      columns.buildArea(spec.destinationWidth, sourceWidth, geometry.originX, geometry.scaleX);
      break;
  }

  const std::int32_t dstChannels = spec.destinationChannels;
  const std::int32_t srcChannels = spec.sourceChannels;
  const std::int32_t* map = spec.channelMap;
  const std::uint8_t* sourcePixels = srcPlane.data;
  std::uint8_t* destPixels = dstPlane.data;

  const float originY = geometry.originY;
  const float scaleY = geometry.scaleY;

  auto renderRows = [&](std::int32_t y) {
    std::vector<std::int32_t> rowTaps;
    std::vector<float> rowWeights;
    rowTaps.reserve(8);
    rowWeights.reserve(8);
    switch (spec.interpolation) {
      case Interpolation::Nearest: {
        const float coordinate = originY + (static_cast<float>(y) + 0.5f) * scaleY;
        std::int32_t index = static_cast<std::int32_t>(std::floor(coordinate));
        index = std::min(std::max(index, 0), sourceHeight - 1);
        rowTaps.push_back(index);
        rowWeights.push_back(1.0f);
        break;
      }
      case Interpolation::Bilinear: {
        const float sample = originY + (static_cast<float>(y) + 0.5f) * scaleY - 0.5f;
        const std::int32_t base = static_cast<std::int32_t>(std::floor(sample));
        const float fraction = sample - static_cast<float>(base);
        const std::int32_t lower = std::min(std::max(base, 0), sourceHeight - 1);
        const std::int32_t upper = std::min(std::max(base + 1, 0), sourceHeight - 1);
        if (lower == upper) {
          rowTaps.push_back(lower);
          rowWeights.push_back(1.0f);
        } else {
          rowTaps.push_back(lower);
          rowWeights.push_back(1.0f - fraction);
          rowTaps.push_back(upper);
          rowWeights.push_back(fraction);
        }
        break;
      }
      case Interpolation::Area: {
        float left = originY + static_cast<float>(y) * scaleY;
        float right = originY + static_cast<float>(y + 1) * scaleY;
        left = std::max(left, 0.0f);
        right = std::min(right, static_cast<float>(sourceHeight));
        if (!(right > left)) {
          rowTaps.push_back(std::min(std::max(static_cast<std::int32_t>(std::floor(left)), 0),
                                     sourceHeight - 1));
          rowWeights.push_back(1.0f);
          break;
        }
        const float total = right - left;
        const std::int32_t first = static_cast<std::int32_t>(std::floor(left));
        const std::int32_t last = static_cast<std::int32_t>(std::ceil(right)) - 1;
        for (std::int32_t j = first; j <= last; ++j) {
          if (j < 0 || j >= sourceHeight) {
            continue;
          }
          const float overlap =
              std::min(right, static_cast<float>(j + 1)) - std::max(left, static_cast<float>(j));
          if (overlap > 0.0f) {
            rowTaps.push_back(j);
            rowWeights.push_back(overlap / total);
          }
        }
        break;
      }
    }

    std::uint8_t* outRow = destPixels + static_cast<std::size_t>(y) * dstPlane.rowStride;
    for (std::int32_t x = 0; x < spec.destinationWidth; ++x) {
      float accumulator[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      const Tap* xBegin = columns.begin(x);
      const Tap* xEnd = columns.end(x);
      for (std::size_t t = 0; t < rowTaps.size(); ++t) {
        const std::uint8_t* row =
            sourcePixels + static_cast<std::size_t>(rowTaps[t]) * srcPlane.rowStride;
        const float rowWeight = rowWeights[t];
        for (const Tap* tap = xBegin; tap != xEnd; ++tap) {
          const std::uint8_t* pixel = row + static_cast<std::size_t>(tap->index) * srcChannels;
          const float weight = rowWeight * tap->weight;
          for (std::int32_t c = 0; c < dstChannels; ++c) {
            accumulator[c] += weight * static_cast<float>(pixel[map[c]]);
          }
        }
      }
      std::uint8_t* outPixel = outRow + static_cast<std::size_t>(x) * dstChannels;
      for (std::int32_t c = 0; c < dstChannels; ++c) {
        float value = accumulator[c];
        value = std::min(std::max(value, 0.0f), 255.0f);
        outPixel[c] = static_cast<std::uint8_t>(value + 0.5f);
      }
    }
  };

  const std::size_t chunk = resampleRowChunk(spec.destinationWidth, dstChannels);
  core::parallelFor(0, static_cast<std::size_t>(spec.destinationHeight), chunk, renderRows);
}

}  // namespace nitro_onnx::vision::internal
