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

// One axis of a bilinear fetch: the two source indices and the weight of the
// second. Computed once per column or row rather than once per pixel.
struct AxisTaps {
  std::int32_t i0 = 0;
  std::int32_t i1 = 0;
  float fraction = 0.0f;
};

AxisTaps bilinearAxis(float coordinate, std::int32_t extent) {
  const float sample = coordinate - 0.5f;
  const std::int32_t base = static_cast<std::int32_t>(std::floor(sample));
  const std::int32_t last = extent - 1;
  AxisTaps taps;
  taps.i0 = std::clamp(base, 0, last);
  taps.i1 = std::clamp(base + 1, 0, last);
  taps.fraction = sample - static_cast<float>(base);
  return taps;
}

std::int32_t nearestIndex(float coordinate, std::int32_t extent) {
  return std::clamp(static_cast<std::int32_t>(std::floor(coordinate)), 0, extent - 1);
}

// The output is Float32, so a chunk counted in 8-bit row bytes would silently
// be four times the size it looks like. The budget here is real output bytes:
// 32 KB is ~4 rows at 640 wide, which measured best across 96x96 through
// 1280x720 on an 8-thread host, and shrinks to a handful of rows on narrow
// outputs so small tensors still get split across workers.
std::size_t fusedRowChunk(std::int32_t width, std::int32_t channels) {
  constexpr std::size_t kChunkBytes = 32 * 1024;
  const std::size_t rowBytes = static_cast<std::size_t>(width) *
                               static_cast<std::size_t>(channels) * sizeof(float);
  const std::size_t rows = kChunkBytes / std::max<std::size_t>(1, rowBytes);
  return std::max<std::size_t>(1, rows);
}

// Six full-width tables are built before the row loop runs. Allocating them
// per call would put six allocations on a path whose whole point is avoiding
// intermediates, so the storage is thread-local and only grows. A nested call
// on the same thread would corrupt the outer tables, so it takes a private
// copy instead.
struct AxisTables {
  std::vector<std::int32_t> realizedColumns;
  std::vector<AxisTaps> lumaTapsX;
  std::vector<AxisTaps> chromaTapsX;
  std::vector<std::int32_t> lumaNearestX;
  std::vector<std::int32_t> chromaNearestX;

  void resize(std::size_t width) {
    realizedColumns.resize(width, 0);
    lumaTapsX.resize(width);
    chromaTapsX.resize(width);
    lumaNearestX.resize(width, 0);
    chromaNearestX.resize(width, 0);
  }
};

thread_local AxisTables sharedTables;
thread_local bool sharedTablesInUse = false;

// Marks the shared tables busy for as long as the call runs, and hands out a
// private copy when the flag is already set.
class TablesLease {
 public:
  explicit TablesLease(std::size_t width) : width_(width) {
    if (sharedTablesInUse) {
      local_.resize(width_);
      tables_ = &local_;
    } else {
      sharedTables.resize(width_);
      sharedTablesInUse = true;
      tables_ = &sharedTables;
    }
  }
  ~TablesLease() {
    if (tables_ == &sharedTables) {
      sharedTablesInUse = false;
    }
  }
  TablesLease(const TablesLease&) = delete;
  TablesLease& operator=(const TablesLease&) = delete;

  AxisTables& operator*() { return *tables_; }

 private:
  std::size_t width_;
  AxisTables local_;
  AxisTables* tables_ = nullptr;
};

// Same expression order as bilinear(), so results stay bit-identical: the
// precomputed taps only move the floor/clamp work out of the pixel loop.
float gather(const ImagePlaneT<const std::uint8_t>& plane, std::int32_t component,
             const AxisTaps& x, const AxisTaps& y) {
  const float top = readSample(plane, x.i0, y.i0, component) * (1.0f - x.fraction) +
                    readSample(plane, x.i1, y.i0, component) * x.fraction;
  const float bottom = readSample(plane, x.i0, y.i1, component) * (1.0f - x.fraction) +
                       readSample(plane, x.i1, y.i1, component) * x.fraction;
  return top * (1.0f - y.fraction) + bottom * y.fraction;
}

void applyFused(const ImageView& src, const FusedSpec& spec, TensorBuffer& dst) {
  validate(src, spec, dst);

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
  const bool area = spec.interpolation == Interpolation::Area;
  const bool nearestSampling = spec.interpolation == Interpolation::Nearest;

  const ImagePlaneT<const std::uint8_t>& packedPlane = src.planes[0];
  const ImagePlaneT<const std::uint8_t>& lumaPlane = src.planes[spec.yuv ? spec.lumaPlane : 0];
  const ImagePlaneT<const std::uint8_t>& chromaPlane = src.planes[spec.yuv ? spec.uPlane : 0];

  // Letterbox pixels are the plan's pad value in pixel space, then normalised
  // like any other sample. The two-stage path writes the same byte and normalises
  // it the same way, so both paths agree pixel for pixel.
  float fillValues[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  // Normalisation divides once per sample; the reciprocal turns the inner loop
  // into a multiply. The resulting 1-ulp difference is three orders of
  // magnitude inside the A-tier tolerance.
  float invStddev[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  for (std::int32_t c = 0; c < channels; ++c) {
    invStddev[c] = 1.0f / spec.stddev[c];
    float value = spec.padPixel * scale;
    if (normalise) {
      value = (value - spec.mean[c]) * invStddev[c];
    }
    fillValues[c] = value;
  }

  // The horizontal mapping is identical on every output row, and the vertical
  // one is identical on every output column. Both used to be recomputed per
  // pixel; the pixel loop now only reads and multiplies. This is the row-block
  // reuse: one pass of geometry for the whole block of rows each task takes.
  TablesLease tablesLease(static_cast<std::size_t>(outputWidth));
  auto& realizedColumns = (*tablesLease).realizedColumns;
  auto& lumaTapsX = (*tablesLease).lumaTapsX;
  auto& chromaTapsX = (*tablesLease).chromaTapsX;
  auto& lumaNearestX = (*tablesLease).lumaNearestX;
  auto& chromaNearestX = (*tablesLease).chromaNearestX;

  for (std::int32_t column = 0; column < outputWidth; ++column) {
    std::int32_t realizedColumn = column;
    if (fit) {
      realizedColumn = column - spec.padLeft;
    } else if (fill) {
      realizedColumn = column + spec.cropX0;
    }
    realizedColumns[column] = realizedColumn;

    const float lumaX =
        geometry.originX + (static_cast<float>(realizedColumn) + 0.5f) * geometry.scaleX;
    const float chromaX = (lumaX - spec.chromaDeltaX) * 0.5f;
    if (nearestSampling) {
      lumaNearestX[column] = nearestIndex(lumaX, lumaPlane.width);
      chromaNearestX[column] = nearestIndex(chromaX, chromaPlane.width);
    } else {
      lumaTapsX[column] = bilinearAxis(lumaX, lumaPlane.width);
      chromaTapsX[column] = bilinearAxis(chromaX, chromaPlane.width);
    }
  }

  const std::size_t planeStride = static_cast<std::size_t>(outputHeight) * outputWidth;

  auto renderRows = [&](std::int32_t row) {
    float* rowOut = output + (nchw ? static_cast<std::size_t>(row) * outputWidth
                                   : static_cast<std::size_t>(row) * outputWidth * channels);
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
    const float chromaY = (lumaY - spec.chromaDeltaY) * 0.5f;

    AxisTaps lumaTapsY;
    AxisTaps chromaTapsY;
    std::int32_t lumaNearestY = 0;
    std::int32_t chromaNearestY = 0;
    if (!area) {
      if (nearestSampling) {
        lumaNearestY = nearestIndex(lumaY, lumaPlane.height);
        chromaNearestY = nearestIndex(chromaY, chromaPlane.height);
      } else {
        lumaTapsY = bilinearAxis(lumaY, lumaPlane.height);
        chromaTapsY = bilinearAxis(chromaY, chromaPlane.height);
      }
    }

    // Letterbox padding is a contiguous run on each side of the sampled span,
    // so fill it once and keep the hot loop free of a per-pixel branch.
    auto fillSpan = [&](std::int32_t first, std::int32_t last) {
      for (std::int32_t column = first; column < last; ++column) {
        for (std::int32_t c = 0; c < channels; ++c) {
          float* destination =
              nchw ? rowOut + static_cast<std::size_t>(c) * planeStride + column
                   : rowOut + static_cast<std::size_t>(column) * channels + c;
          *destination = fillValues[c];
        }
      }
    };

    if (paddingRow) {
      fillSpan(0, outputWidth);
      return;
    }

    std::int32_t firstSample = 0;
    std::int32_t lastSample = outputWidth;
    if (fit) {
      firstSample = std::min(std::max(spec.padLeft, 0), outputWidth);
      lastSample = std::min(std::max(spec.padLeft + spec.realizedWidth, firstSample), outputWidth);
      fillSpan(0, firstSample);
      fillSpan(lastSample, outputWidth);
    }

    for (std::int32_t column = firstSample; column < lastSample; ++column) {
      float samples[4] = {0.0f, 0.0f, 0.0f, 1.0f};
      if (area) {
        const float left = geometry.originX +
                           static_cast<float>(realizedColumns[column]) * geometry.scaleX;
        const float right = left + geometry.scaleX;
        for (std::int32_t c = 0; c < channels; ++c) {
          samples[c] = areaSample(packedPlane, spec.channelMap[c], geometry, left, right, top,
                                  bottom);
        }
      } else if (spec.yuv) {
        const ImagePlaneT<const std::uint8_t>& uPlane = src.planes[spec.uPlane];
        const ImagePlaneT<const std::uint8_t>& vPlane = src.planes[spec.vPlane];
        float lumaValue;
        float uValue;
        float vValue;
        if (nearestSampling) {
          lumaValue = readSample(lumaPlane, lumaNearestX[column], lumaNearestY, 0);
          uValue = readSample(uPlane, chromaNearestX[column], chromaNearestY, spec.uComponent);
          vValue = readSample(vPlane, chromaNearestX[column], chromaNearestY, spec.vComponent);
        } else {
          lumaValue = gather(lumaPlane, 0, lumaTapsX[column], lumaTapsY);
          uValue = gather(uPlane, spec.uComponent, chromaTapsX[column], chromaTapsY);
          vValue = gather(vPlane, spec.vComponent, chromaTapsX[column], chromaTapsY);
        }
        float rgb[3];
        yuvToRgb(lumaValue, uValue, vValue, spec.yuvCoefficients, rgb);
        samples[0] = rgb[0];
        samples[1] = rgb[1];
        samples[2] = rgb[2];
        samples[3] = 255.0f;
      } else if (nearestSampling) {
        // One address per pixel, then one byte per channel: the per-sample
        // stride arithmetic was four multiplies per channel before.
        const std::uint8_t* sample =
            packedPlane.data + static_cast<std::size_t>(lumaNearestY) * packedPlane.rowStride +
            static_cast<std::size_t>(lumaNearestX[column]) * packedPlane.pixelStride;
        for (std::int32_t c = 0; c < channels; ++c) {
          samples[c] = static_cast<float>(sample[spec.channelMap[c]]);
        }
      } else {
        // Same as gathering through readSample(), but the four tap addresses
        // are resolved once instead of once per channel. Expression order is
        // unchanged, so the result stays bit-identical to the oracle path.
        const std::size_t row0 = static_cast<std::size_t>(lumaTapsY.i0) * packedPlane.rowStride;
        const std::size_t row1 = static_cast<std::size_t>(lumaTapsY.i1) * packedPlane.rowStride;
        const std::size_t column0 =
            static_cast<std::size_t>(lumaTapsX[column].i0) * packedPlane.pixelStride;
        const std::size_t column1 =
            static_cast<std::size_t>(lumaTapsX[column].i1) * packedPlane.pixelStride;
        const std::uint8_t* const p00 = packedPlane.data + row0 + column0;
        const std::uint8_t* const p10 = packedPlane.data + row0 + column1;
        const std::uint8_t* const p01 = packedPlane.data + row1 + column0;
        const std::uint8_t* const p11 = packedPlane.data + row1 + column1;
        const float fractionX = lumaTapsX[column].fraction;
        const float fractionY = lumaTapsY.fraction;
        for (std::int32_t c = 0; c < channels; ++c) {
          const std::int32_t component = spec.channelMap[c];
          const float top = static_cast<float>(p00[component]) * (1.0f - fractionX) +
                            static_cast<float>(p10[component]) * fractionX;
          const float bottom = static_cast<float>(p01[component]) * (1.0f - fractionX) +
                               static_cast<float>(p11[component]) * fractionX;
          samples[c] = top * (1.0f - fractionY) + bottom * fractionY;
        }
      }

      for (std::int32_t c = 0; c < channels; ++c) {
        // Clamp before normalising, exactly as the oracle does: bilinear chroma
        // can overshoot past the RGB cube, and letting a -3 saturate through
        // would put a large error in the tensor where the 8-bit path saw 0.
        const float clamped = std::clamp(samples[c], 0.0f, 255.0f);
        float value = clamped * scale;
        if (normalise) {
          value = (value - spec.mean[c]) * invStddev[c];
        }
        float* destination = nchw ? rowOut + static_cast<std::size_t>(c) * planeStride + column
                                  : rowOut + static_cast<std::size_t>(column) * channels + c;
        *destination = value;
      }
    }
  };

  const std::size_t grain = fusedRowChunk(outputWidth, channels);
  core::parallelFor(0, static_cast<std::size_t>(outputHeight), grain,
                    [&](std::size_t index) { renderRows(static_cast<std::int32_t>(index)); });
}

}  // namespace nitro_onnx::vision::internal
