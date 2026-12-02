#include "internal/fused_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "internal/resample.hpp"
#include "nitro_onnx/core/parallel.hpp"
#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision::internal {
namespace {

float readSample(const ImagePlaneT<const std::uint8_t>& plane, std::int32_t x, std::int32_t y,
                 std::int32_t component) {
  return static_cast<float>(
      plane.data[static_cast<std::size_t>(y) * plane.rowStride +
                 static_cast<std::size_t>(x) * plane.pixelStride +
                 static_cast<std::size_t>(component)]);
}

float bilinear(const ImagePlaneT<const std::uint8_t>& plane, std::int32_t component, float x,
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

  const float top = readSample(plane, x0, y0, component) * (1.0f - fx) +
                    readSample(plane, x1, y0, component) * fx;
  const float bottom = readSample(plane, x0, y1, component) * (1.0f - fx) +
                       readSample(plane, x1, y1, component) * fx;
  return top * (1.0f - fy) + bottom * fy;
}

float nearest(const ImagePlaneT<const std::uint8_t>& plane, std::int32_t component, float x,
              float y) {
  const std::int32_t px = std::clamp(static_cast<std::int32_t>(std::floor(x)), 0, plane.width - 1);
  const std::int32_t py = std::clamp(static_cast<std::int32_t>(std::floor(y)), 0, plane.height - 1);
  return readSample(plane, px, py, component);
}

struct RowGeometry {
  float originX = 0.0f;
  float originY = 0.0f;
  float scaleX = 1.0f;
  float scaleY = 1.0f;
};

RowGeometry geometryOf(const FusedSpec& spec) {
  RowGeometry geometry;
  geometry.originX = spec.roi.x0;
  geometry.originY = spec.roi.y0;
  geometry.scaleX = (spec.roi.x1 - spec.roi.x0) / static_cast<float>(spec.realizedWidth);
  geometry.scaleY = (spec.roi.y1 - spec.roi.y0) / static_cast<float>(spec.realizedHeight);
  return geometry;
}

void validate(const ImageView& src, const FusedSpec& spec, const TensorBuffer& dst) {
  if (src.planeCount != 1 && !spec.yuv) {
    throw Error(Error::Code::InvalidArgument, "fused: a single-plane source is required");
  }
  if (spec.yuv) {
    if (src.planeCount < 2) {
      throw Error(Error::Code::InvalidArgument, "fused: a subsampled source needs two or more planes");
    }
    if (spec.lumaPlane < 0 || spec.uPlane < 0 || spec.vPlane < 0 ||
        spec.lumaPlane >= src.planeCount || spec.uPlane >= src.planeCount ||
        spec.vPlane >= src.planeCount) {
      throw Error(Error::Code::InvalidArgument, "fused: chroma plane index is out of range");
    }
    // Area over a subsampled source has no defined chroma footprint yet, which
    // is the same line the oracle draws (scalar_reference.cpp).
    if (spec.interpolation == Interpolation::Area) {
      throw Error(Error::Code::UnsupportedOperation,
                  "fused: area over a subsampled source is not supported");
    }
  }
  if (src.planes[0].data == nullptr) {
    throw Error(Error::Code::InvalidArgument, "fused: null source pointer");
  }
  if (spec.outputChannels < 1 || spec.outputChannels > 4) {
    throw Error(Error::Code::InvalidArgument, "fused: output channel count");
  }
  if (!(spec.realizedWidth > 0) || !(spec.realizedHeight > 0)) {
    throw Error(Error::Code::InvalidArgument, "fused: non-positive realized extent");
  }
  if (spec.interpolation == Interpolation::Area &&
      (spec.realizedWidth > spec.roi.x1 - spec.roi.x0 ||
       spec.realizedHeight > spec.roi.y1 - spec.roi.y0)) {
    throw Error(Error::Code::UnsupportedOperation, "fused: area upsampling is not supported");
  }
  if (dst.empty()) {
    throw Error(Error::Code::InvalidArgument, "fused: empty destination");
  }
  const std::vector<std::int64_t>& shape = dst.shape();
  const std::int64_t width = spec.outputWidth;
  const std::int64_t height = spec.outputHeight;
  const std::int64_t channels = spec.outputChannels;
  const bool nchw = spec.layout == TensorLayout::NCHW;
  const std::vector<std::int64_t> expected =
      nchw ? std::vector<std::int64_t>{1, channels, height, width}
           : std::vector<std::int64_t>{1, height, width, channels};
  if (shape != expected) {
    throw Error(Error::Code::InvalidArgument, "fused: destination shape disagrees with the plan");
  }
}

// Box average over the output pixel's source footprint, matching the two-stage
// Area kernel's definition.
float areaSample(const ImagePlaneT<const std::uint8_t>& plane, std::int32_t component,
                 const RowGeometry& geometry, float left, float right, float top, float bottom) {
  const float clippedLeft = std::max(left, 0.0f);
  const float clippedRight = std::min(right, static_cast<float>(plane.width));
  const float clippedTop = std::max(top, 0.0f);
  const float clippedBottom = std::min(bottom, static_cast<float>(plane.height));

  float sum = 0.0f;
  float total = 0.0f;
  if (clippedRight > clippedLeft && clippedBottom > clippedTop) {
    for (std::int32_t py = static_cast<std::int32_t>(std::floor(clippedTop));
         py <= static_cast<std::int32_t>(std::ceil(clippedBottom)) - 1; ++py) {
      if (py < 0 || py >= plane.height) {
        continue;
      }
      const float yOverlap = std::min(clippedBottom, static_cast<float>(py + 1)) -
                             std::max(clippedTop, static_cast<float>(py));
      if (!(yOverlap > 0.0f)) {
        continue;
      }
      for (std::int32_t px = static_cast<std::int32_t>(std::floor(clippedLeft));
           px <= static_cast<std::int32_t>(std::ceil(clippedRight)) - 1; ++px) {
        if (px < 0 || px >= plane.width) {
          continue;
        }
        const float xOverlap = std::min(clippedRight, static_cast<float>(px + 1)) -
                               std::max(clippedLeft, static_cast<float>(px));
        if (!(xOverlap > 0.0f)) {
          continue;
        }
        sum += xOverlap * yOverlap * readSample(plane, px, py, component);
        total += xOverlap * yOverlap;
      }
    }
  }
  if (total > 0.0f) {
    return sum / total;
  }
  // Entirely outside the source: clamp to the nearest edge sample.
  return nearest(plane, component, std::clamp(left + geometry.scaleX * 0.5f, 0.0f,
                                              static_cast<float>(plane.width)) ,
                 std::clamp(top + geometry.scaleY * 0.5f, 0.0f, static_cast<float>(plane.height)));
}

}  // namespace

void applyFused(const ImageView& src, const FusedSpec& spec, TensorBuffer& dst) {
  validate(src, spec, dst);

  const ImagePlaneT<const std::uint8_t>& plane = src.planes[0];
  const RowGeometry geometry = geometryOf(spec);
  float* output = static_cast<float*>(dst.mutableData());

  const std::int32_t outputWidth = spec.outputWidth;
  const std::int32_t outputHeight = spec.outputHeight;
  const std::int32_t channels = spec.outputChannels;
  const bool nchw = spec.layout == TensorLayout::NCHW;
  const bool fit = spec.mode == ResizeMode::Fit;
  const bool fill = spec.mode == ResizeMode::Fill;
  const bool normalise = spec.normalise;
  const float scale = spec.scale;

  // Letterbox pixels are 0 in pixel space, then normalised like any other
  // sample: that is what the two-stage path produced, and treating them as
  // literal zeros would shift every padded detection model's activations.
  float fillValues[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (std::int32_t c = 0; c < channels; ++c) {
    float value = 0.0f * scale;
    if (normalise) {
      value = (value - spec.mean[c]) / spec.stddev[c];
    }
    fillValues[c] = value;
  }

  auto renderRows = [&](std::int32_t row) {
    // Every output row maps to one realized row; rows outside the realization
    // are pure padding.
    std::int32_t realizedRow = row;
    bool paddingRow = false;
    if (fit) {
      realizedRow = row - spec.padTop;
      paddingRow = realizedRow < 0 || realizedRow >= spec.realizedHeight;
    } else if (fill) {
      realizedRow = row + spec.cropY0;
    }

    const float lumaY = geometry.originY + (static_cast<float>(realizedRow) + 0.5f) * geometry.scaleY;
    const float top = geometry.originY + static_cast<float>(realizedRow) * geometry.scaleY;
    const float bottom = geometry.originY + static_cast<float>(realizedRow + 1) * geometry.scaleY;

    for (std::int32_t column = 0; column < outputWidth; ++column) {
      std::int32_t realizedColumn = column;
      bool paddingColumn = false;
      if (fit) {
        realizedColumn = column - spec.padLeft;
        paddingColumn = realizedColumn < 0 || realizedColumn >= spec.realizedWidth;
      } else if (fill) {
        realizedColumn = column + spec.cropX0;
      }

      if (paddingRow || paddingColumn) {
        for (std::int32_t c = 0; c < channels; ++c) {
          const std::size_t index =
              nchw ? static_cast<std::size_t>(c) * outputHeight * outputWidth +
                         static_cast<std::size_t>(row) * outputWidth + column
                   : static_cast<std::size_t>(row) * outputWidth * channels + column * channels + c;
          output[index] = fillValues[c];
        }
        continue;
      }

      const float lumaX =
          geometry.originX + (static_cast<float>(realizedColumn) + 0.5f) * geometry.scaleX;

      float samples[4] = {0.0f, 0.0f, 0.0f, 1.0f};
      if (spec.yuv) {
        // Chroma sits at its own coordinate: (luma - delta) / 2, where delta is
        // the siting offset from §8.3. Sampling chroma in place instead of
        // upsampling the whole plane first is what removes the intermediate.
        const bool useNearest = spec.interpolation == Interpolation::Nearest;
        const ImagePlaneT<const std::uint8_t>& lumaPlane = src.planes[spec.lumaPlane];
        const ImagePlaneT<const std::uint8_t>& uPlane = src.planes[spec.uPlane];
        const ImagePlaneT<const std::uint8_t>& vPlane = src.planes[spec.vPlane];
        const float lumaValue = useNearest ? nearest(lumaPlane, 0, lumaX, lumaY)
                                           : bilinear(lumaPlane, 0, lumaX, lumaY);
        const float chromaX = (lumaX - spec.chromaDeltaX) * 0.5f;
        const float chromaY = (lumaY - spec.chromaDeltaY) * 0.5f;
        const float uValue =
            useNearest ? nearest(uPlane, spec.uComponent, chromaX, chromaY)
                       : bilinear(uPlane, spec.uComponent, chromaX, chromaY);
        const float vValue =
            useNearest ? nearest(vPlane, spec.vComponent, chromaX, chromaY)
                       : bilinear(vPlane, spec.vComponent, chromaX, chromaY);
        float rgb[3];
        yuvToRgb(lumaValue, uValue, vValue, spec.yuvCoefficients, rgb);
        samples[0] = rgb[0];
        samples[1] = rgb[1];
        samples[2] = rgb[2];
        samples[3] = 255.0f;
      } else if (spec.interpolation == Interpolation::Area) {
        const float left = geometry.originX + static_cast<float>(realizedColumn) * geometry.scaleX;
        const float right = left + geometry.scaleX;
        for (std::int32_t c = 0; c < channels; ++c) {
          samples[c] = areaSample(plane, spec.channelMap[c], geometry, left, right, top, bottom);
        }
      } else {
        const bool useNearest = spec.interpolation == Interpolation::Nearest;
        for (std::int32_t c = 0; c < channels; ++c) {
          const std::int32_t component = spec.channelMap[c];
          samples[c] = useNearest ? nearest(plane, component, lumaX, lumaY)
                                  : bilinear(plane, component, lumaX, lumaY);
        }
      }

      for (std::int32_t c = 0; c < channels; ++c) {
        // Clamp before normalising, exactly as the oracle does: bilinear chroma
        // can overshoot past the RGB cube, and letting a -3 saturate through
        // would put a large error in the tensor where the 8-bit path saw 0.
        const float clamped = std::clamp(samples[c], 0.0f, 255.0f);
        float value = clamped * scale;
        if (normalise) {
          value = (value - spec.mean[c]) / spec.stddev[c];
        }
        const std::size_t index =
            nchw ? static_cast<std::size_t>(c) * outputHeight * outputWidth +
                       static_cast<std::size_t>(row) * outputWidth + column
                 : static_cast<std::size_t>(row) * outputWidth * channels + column * channels + c;
        output[index] = value;
      }
    }
  };

  const std::size_t grain = resampleRowChunk(outputWidth, channels);
  core::parallelFor(0, static_cast<std::size_t>(outputHeight), grain,
                    [&](std::size_t index) { renderRows(static_cast<std::int32_t>(index)); });
}

}  // namespace nitro_onnx::vision::internal
