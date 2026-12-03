#include "nitro_onnx/vision/warp.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

#include "nitro_onnx/vision/error.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"

namespace nitro_onnx::vision {

namespace {

struct Rgb {
  float r = 0.0f;
  float g = 0.0f;
  float b = 0.0f;
};

void validate(const ImageView& source, const Quad& quad, const WarpOptions& options) {
  const ViewCheck check = checkView(source);
  if (!check.ok()) {
    throw Error(Error::Code::InvalidArgument,
                "warpQuadToTensor: " + std::string(toString(check.issue)));
  }
  if (source.planeCount != 1) {
    throw Error(Error::Code::UnsupportedFormat,
                "warpQuadToTensor: a quad crop needs a single-plane image");
  }
  if (options.width <= 0 || options.height <= 0) {
    throw Error(Error::Code::InvalidArgument,
                "warpQuadToTensor: output extents must be positive");
  }
  const PixelFormat format = source.format;
  if (format != PixelFormat::Gray8 && format != PixelFormat::RGB888 &&
      format != PixelFormat::BGR888 && format != PixelFormat::RGBA8888 &&
      format != PixelFormat::BGRA8888) {
    throw Error(Error::Code::UnsupportedFormat,
                "warpQuadToTensor: unsupported source format");
  }
  for (const PointF& p : quad) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      throw Error(Error::Code::InvalidArgument, "warpQuadToTensor: quad has a non-finite point");
    }
  }
  const double area = 0.5 * std::abs(
      (quad[0].x * quad[1].y - quad[1].x * quad[0].y) +
      (quad[1].x * quad[2].y - quad[2].x * quad[1].y) +
      (quad[2].x * quad[3].y - quad[3].x * quad[2].y) +
      (quad[3].x * quad[0].y - quad[0].x * quad[3].y));
  if (!(area > 1e-3)) {
    throw Error(Error::Code::InvalidArgument, "warpQuadToTensor: quad has no area");
  }
  if (options.normalize.meanNormalized.size() != 0 &&
      options.normalize.meanNormalized.size() != 3) {
    throw Error(Error::Code::InvalidArgument,
                "warpQuadToTensor: meanNormalized must have three entries");
  }
  if (options.normalize.stdNormalized.size() != 0 &&
      options.normalize.stdNormalized.size() != 3) {
    throw Error(Error::Code::InvalidArgument,
                "warpQuadToTensor: stdNormalized must have three entries");
  }
  if (!std::isfinite(options.normalize.scale)) {
    throw Error(Error::Code::InvalidArgument,
                "warpQuadToTensor: normalize.scale must be finite");
  }
  for (float mean : options.normalize.meanNormalized) {
    if (!std::isfinite(mean)) {
      throw Error(Error::Code::InvalidArgument,
                  "warpQuadToTensor: meanNormalized entries must be finite");
    }
  }
  for (float std : options.normalize.stdNormalized) {
    if (!(std > 0.0f) || !std::isfinite(std)) {
      throw Error(Error::Code::InvalidArgument,
                  "warpQuadToTensor: stdNormalized entries must be positive");
    }
  }
}

// Unit square -> quad, returned as [a b c; d e f; g h 1]. The inverse (source
// pixel -> unit square) is what sampling needs, so the caller inverts it once.
std::array<double, 9> homography(const Quad& quad) {
  // A rotated rectangle (including the 180-degree order used by the OCR
  // classifier) is an affine map. The projective equations leave g/h
  // unconstrained for a pure flip, so solve affine first and only fall through
  // to the full DLT when the fourth corner actually needs perspective.
  const double a = quad[1].x - quad[0].x;
  const double b = quad[3].x - quad[0].x;
  const double c = quad[0].x;
  const double d = quad[1].y - quad[0].y;
  const double e = quad[3].y - quad[0].y;
  const double f = quad[0].y;
  const double px = a + b + c;
  const double py = d + e + f;
  const double residual = std::hypot(px - quad[2].x, py - quad[2].y);
  if (residual <= 0.5) {
    return {a, b, c, d, e, f, 0.0, 0.0, 1.0};
  }

  // Unknowns a,b,c,d,e,f,g,h; one row per corner, with the constant term on
  // the right-hand side.
  double rows[8][9] = {};
  const double uv[4][2] = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
  for (int i = 0; i < 4; ++i) {
    const double u = uv[i][0];
    const double v = uv[i][1];
    const double x = quad[i].x;
    const double y = quad[i].y;
    rows[i * 2][0] = u;
    rows[i * 2][1] = v;
    rows[i * 2][2] = 1.0;
    rows[i * 2][6] = -u * x;
    rows[i * 2][7] = -v * x;
    rows[i * 2][8] = x;
    rows[i * 2 + 1][3] = u;
    rows[i * 2 + 1][4] = v;
    rows[i * 2 + 1][5] = 1.0;
    rows[i * 2 + 1][6] = -u * y;
    rows[i * 2 + 1][7] = -v * y;
    rows[i * 2 + 1][8] = y;
  }

  for (int col = 0; col < 8; ++col) {
    int pivot = col;
    for (int row = col + 1; row < 8; ++row) {
      if (std::abs(rows[row][col]) > std::abs(rows[pivot][col])) {
        pivot = row;
      }
    }
    if (!(std::abs(rows[pivot][col]) > 1e-12)) {
      throw Error(Error::Code::InvalidArgument,
                  "warpQuadToTensor: quad is degenerate and has no projective mapping");
    }
    if (pivot != col) {
      for (int k = col; k < 9; ++k) {
        std::swap(rows[col][k], rows[pivot][k]);
      }
    }
    const double divisor = rows[col][col];
    for (int k = col; k < 9; ++k) {
      rows[col][k] /= divisor;
    }
    for (int row = 0; row < 8; ++row) {
      if (row == col) {
        continue;
      }
      const double factor = rows[row][col];
      if (factor == 0.0) {
        continue;
      }
      for (int k = col; k < 9; ++k) {
        rows[row][k] -= factor * rows[col][k];
      }
    }
  }

  return {rows[0][8], rows[1][8], rows[2][8], rows[3][8], rows[4][8],
          rows[5][8], rows[6][8], rows[7][8], 1.0};
}



Rgb pixelAt(const ImageView& view, std::int32_t x, std::int32_t y) {
  const std::uint8_t* row = view.planes[0].data + static_cast<std::size_t>(y) * view.planes[0].rowStride;
  const std::uint8_t* p = row + static_cast<std::size_t>(x) * view.planes[0].pixelStride;
  switch (view.format) {
    case PixelFormat::Gray8:
      return {static_cast<float>(p[0]), static_cast<float>(p[0]), static_cast<float>(p[0])};
    case PixelFormat::RGB888:
      return {static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])};
    case PixelFormat::BGR888:
      return {static_cast<float>(p[2]), static_cast<float>(p[1]), static_cast<float>(p[0])};
    case PixelFormat::RGBA8888:
      return {static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])};
    case PixelFormat::BGRA8888:
      return {static_cast<float>(p[2]), static_cast<float>(p[1]), static_cast<float>(p[0])};
    default:
      break;
  }
  return {};
}

Rgb sample(const ImageView& view, double sx, double sy) {
  // Continuous coordinates use pixel edges; bilinear interpolation is indexed
  // from pixel centres, hence the half-pixel shift.
  sx -= 0.5;
  sy -= 0.5;
  const double clampedX = std::clamp(sx, 0.0, static_cast<double>(view.width - 1));
  const double clampedY = std::clamp(sy, 0.0, static_cast<double>(view.height - 1));
  const std::int32_t x0 = static_cast<std::int32_t>(std::floor(clampedX));
  const std::int32_t y0 = static_cast<std::int32_t>(std::floor(clampedY));
  const std::int32_t x1 = std::min(x0 + 1, view.width - 1);
  const std::int32_t y1 = std::min(y0 + 1, view.height - 1);
  const float fx = static_cast<float>(clampedX - x0);
  const float fy = static_cast<float>(clampedY - y0);

  const Rgb a = pixelAt(view, x0, y0);
  const Rgb b = pixelAt(view, x1, y0);
  const Rgb c = pixelAt(view, x0, y1);
  const Rgb d = pixelAt(view, x1, y1);
  const auto mix = [fx, fy](float v00, float v10, float v01, float v11) {
    return (v00 * (1.0f - fx) + v10 * fx) * (1.0f - fy) +
           (v01 * (1.0f - fx) + v11 * fx) * fy;
  };
  return {mix(a.r, b.r, c.r, d.r), mix(a.g, b.g, c.g, d.g), mix(a.b, b.b, c.b, d.b)};
}

}  // namespace

TensorBuffer warpQuadToTensor(const ImageView& source, const Quad& quad,
                              const WarpOptions& options) {
  validate(source, quad, options);

  // `homography` already maps destination (u, v) -> source pixels, which is
  // exactly what sampling needs. Inverting it would return unit-square
  // coordinates and clamp every sample into the top-left pixel.
  const auto project = homography(quad);

  const std::vector<std::int64_t> shape =
      options.layout == TensorLayout::NCHW
          ? std::vector<std::int64_t>{1, 3, options.height, options.width}
          : std::vector<std::int64_t>{1, options.height, options.width, 3};
  TensorBuffer output = TensorBuffer::alloc(shape, core::DType::Float32);
  float* data = static_cast<float*>(output.mutableData());

  const float scale = options.normalize.scale;
  const auto normalised = [&](float value, std::size_t channel) {
    const float mean = options.normalize.meanNormalized.empty()
                           ? 0.0f
                           : options.normalize.meanNormalized[channel];
    const float std = options.normalize.stdNormalized.empty()
                          ? 1.0f
                          : options.normalize.stdNormalized[channel];
    return (value * scale - mean) / std;
  };

  for (std::int32_t y = 0; y < options.height; ++y) {
    const double v = (static_cast<double>(y) + 0.5) / options.height;
    for (std::int32_t x = 0; x < options.width; ++x) {
      const double u = (static_cast<double>(x) + 0.5) / options.width;
      const double denominator = project[6] * u + project[7] * v + project[8];
      if (!(std::abs(denominator) > 1e-12)) {
        throw Error(Error::Code::InvalidArgument,
                    "warpQuadToTensor: a destination pixel maps to infinity");
      }
      const double sx = (project[0] * u + project[1] * v + project[2]) / denominator;
      const double sy = (project[3] * u + project[4] * v + project[5]) / denominator;
      const Rgb rgb = sample(source, sx, sy);
      const float values[3] = {rgb.r, rgb.g, rgb.b};
      for (std::size_t channel = 0; channel < 3; ++channel) {
        const std::size_t index =
            options.layout == TensorLayout::NCHW
                ? (channel * static_cast<std::size_t>(options.height) + y) * options.width + x
                : (static_cast<std::size_t>(y) * options.width + x) * 3 + channel;
        data[index] = normalised(values[channel], channel);
      }
    }
  }
  return output;
}

ImageBuffer warpQuadToImage(const ImageView& source, const Quad& quad,
                            const WarpImageOptions& options) {
  const ViewCheck check = checkView(source);
  if (!check.ok()) {
    throw Error(Error::Code::InvalidArgument,
                "warpQuadToImage: " + std::string(toString(check.issue)));
  }
  if (source.planeCount != 1) {
    throw Error(Error::Code::UnsupportedFormat,
                "warpQuadToImage: a quad crop needs a single-plane image");
  }
  if (options.width <= 0 || options.height <= 0) {
    throw Error(Error::Code::InvalidArgument,
                "warpQuadToImage: output extents must be positive");
  }
  if (options.format != PixelFormat::RGB888 && options.format != PixelFormat::RGBA8888 &&
      options.format != PixelFormat::Gray8) {
    throw Error(Error::Code::UnsupportedFormat,
                "warpQuadToImage: destination must be rgb888, rgba8888 or gray8");
  }
  for (const PointF& p : quad) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
      throw Error(Error::Code::InvalidArgument, "warpQuadToImage: quad has a non-finite point");
    }
  }
  const double area = 0.5 * std::abs(
      (quad[0].x * quad[1].y - quad[1].x * quad[0].y) +
      (quad[1].x * quad[2].y - quad[2].x * quad[1].y) +
      (quad[2].x * quad[3].y - quad[3].x * quad[2].y) +
      (quad[3].x * quad[0].y - quad[0].x * quad[3].y));
  if (!(area > 1e-3)) {
    throw Error(Error::Code::InvalidArgument, "warpQuadToImage: quad has no area");
  }

  const auto project = homography(quad);
  ImageBuffer output = ImageBuffer::alloc(options.width, options.height, options.format);
  MutableImageView view = output.mutableView();
  std::uint8_t* pixels = view.planes[0].data;
  const std::size_t pixelStride = view.planes[0].pixelStride;
  const std::size_t rowStride = view.planes[0].rowStride;

  for (std::int32_t y = 0; y < options.height; ++y) {
    const double v = (static_cast<double>(y) + 0.5) / options.height;
    std::uint8_t* row = pixels + static_cast<std::size_t>(y) * rowStride;
    for (std::int32_t x = 0; x < options.width; ++x) {
      const double u = (static_cast<double>(x) + 0.5) / options.width;
      const double denominator = project[6] * u + project[7] * v + project[8];
      if (!(std::abs(denominator) > 1e-12)) {
        throw Error(Error::Code::InvalidArgument,
                    "warpQuadToImage: a destination pixel maps to infinity");
      }
      const double sx = (project[0] * u + project[1] * v + project[2]) / denominator;
      const double sy = (project[3] * u + project[4] * v + project[5]) / denominator;
      const Rgb rgb = sample(source, sx, sy);
      std::uint8_t* pixel = row + static_cast<std::size_t>(x) * pixelStride;
      if (options.format == PixelFormat::Gray8) {
        pixel[0] = static_cast<std::uint8_t>(std::clamp(
            std::lround((rgb.r * 0.299 + rgb.g * 0.587 + rgb.b * 0.114)), 0L, 255L));
      } else {
        pixel[0] = static_cast<std::uint8_t>(std::lround(rgb.r));
        pixel[1] = static_cast<std::uint8_t>(std::lround(rgb.g));
        pixel[2] = static_cast<std::uint8_t>(std::lround(rgb.b));
        if (options.format == PixelFormat::RGBA8888) {
          pixel[3] = 255;
        }
      }
    }
  }
  return output;
}

}  // namespace nitro_onnx::vision
