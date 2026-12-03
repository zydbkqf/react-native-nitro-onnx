#include "nitro_onnx/vision/face_align.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {

namespace {

constexpr std::array<PointF, 5> kArcFaceTemplate = {{
    {38.2946f, 51.6963f},
    {73.5318f, 51.5014f},
    {56.0252f, 71.7366f},
    {41.5493f, 92.3655f},
    {70.7299f, 92.2041f},
}};

// Least-squares similarity: x' = a*x - b*y + tx, y' = b*x + a*y + ty.
struct Similarity {
  double a = 0.0;
  double b = 0.0;
  double tx = 0.0;
  double ty = 0.0;
};

Similarity solveSimilarity(const std::array<PointF, 5>& source,
                           const std::array<PointF, 5>& target) {
  double ata[4][4] = {};
  double atb[4] = {};
  for (std::size_t i = 0; i < 5; ++i) {
    const double x = source[i].x;
    const double y = source[i].y;
    const double rows[2][4] = {{x, -y, 1.0, 0.0}, {y, x, 0.0, 1.0}};
    const double rhs[2] = {target[i].x, target[i].y};
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 4; ++c) {
        for (int k = 0; k < 4; ++k) {
          ata[c][k] += rows[r][c] * rows[r][k];
        }
        atb[c] += rows[r][c] * rhs[r];
      }
    }
  }

  double augmented[4][5] = {};
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      augmented[r][c] = ata[r][c];
    }
    augmented[r][4] = atb[r];
  }
  for (int column = 0; column < 4; ++column) {
    int pivot = column;
    for (int row = column + 1; row < 4; ++row) {
      if (std::abs(augmented[row][column]) > std::abs(augmented[pivot][column])) {
        pivot = row;
      }
    }
    if (!(std::abs(augmented[pivot][column]) > 1e-12)) {
      throw Error(Error::Code::InvalidArgument, "alignFace: landmarks are degenerate");
    }
    if (pivot != column) {
      for (int c = 0; c < 5; ++c) {
        std::swap(augmented[pivot][c], augmented[column][c]);
      }
    }
    const double divisor = augmented[column][column];
    for (int c = column; c < 5; ++c) {
      augmented[column][c] /= divisor;
    }
    for (int row = 0; row < 4; ++row) {
      if (row == column) {
        continue;
      }
      const double factor = augmented[row][column];
      for (int c = column; c < 5; ++c) {
        augmented[row][c] -= factor * augmented[column][c];
      }
    }
  }

  Similarity result{augmented[0][4], augmented[1][4], augmented[2][4], augmented[3][4]};
  const double scale = std::hypot(result.a, result.b);
  if (!std::isfinite(scale) || !(scale > 1e-9)) {
    throw Error(Error::Code::InvalidArgument, "alignFace: landmarks collapse to one point");
  }
  return result;
}

struct Rgb {
  float r = 0.0f;
  float g = 0.0f;
  float b = 0.0f;
};

Rgb readPixel(const ImageView& view, std::int32_t x, std::int32_t y) {
  const std::uint8_t* row = view.planes[0].data + static_cast<std::size_t>(y) *
                                                     view.planes[0].rowStride;
  const std::uint8_t* pixel = row + static_cast<std::size_t>(x) *
                                      view.planes[0].pixelStride;
  switch (view.format) {
    case PixelFormat::Gray8:
      return {static_cast<float>(pixel[0]), static_cast<float>(pixel[0]),
              static_cast<float>(pixel[0])};
    case PixelFormat::RGB888:
      return {static_cast<float>(pixel[0]), static_cast<float>(pixel[1]),
              static_cast<float>(pixel[2])};
    case PixelFormat::BGR888:
      return {static_cast<float>(pixel[2]), static_cast<float>(pixel[1]),
              static_cast<float>(pixel[0])};
    case PixelFormat::RGBA8888:
      return {static_cast<float>(pixel[0]), static_cast<float>(pixel[1]),
              static_cast<float>(pixel[2])};
    case PixelFormat::BGRA8888:
      return {static_cast<float>(pixel[2]), static_cast<float>(pixel[1]),
              static_cast<float>(pixel[0])};
    default:
      throw Error(Error::Code::UnsupportedFormat,
                  "alignFace: unsupported source pixel format");
  }
}

Rgb sampleBilinear(const ImageView& view, double x, double y) {
  const double clampedX = std::clamp(x, 0.0, static_cast<double>(view.width - 1));
  const double clampedY = std::clamp(y, 0.0, static_cast<double>(view.height - 1));
  const std::int32_t x0 = static_cast<std::int32_t>(std::floor(clampedX));
  const std::int32_t y0 = static_cast<std::int32_t>(std::floor(clampedY));
  const std::int32_t x1 = std::min(x0 + 1, view.width - 1);
  const std::int32_t y1 = std::min(y0 + 1, view.height - 1);
  const float fx = static_cast<float>(clampedX - x0);
  const float fy = static_cast<float>(clampedY - y0);

  const Rgb p00 = readPixel(view, x0, y0);
  const Rgb p10 = readPixel(view, x1, y0);
  const Rgb p01 = readPixel(view, x0, y1);
  const Rgb p11 = readPixel(view, x1, y1);
  const auto lerp = [fx, fy](float a, float b, float c, float d) {
    const float top = a + (b - a) * fx;
    const float bottom = c + (d - c) * fx;
    return top + (bottom - top) * fy;
  };
  return {lerp(p00.r, p10.r, p01.r, p11.r), lerp(p00.g, p10.g, p01.g, p11.g),
          lerp(p00.b, p10.b, p01.b, p11.b)};
}

}  // namespace

ImageBuffer alignFace(const ImageView& source, const std::array<PointF, 5>& landmarks,
                      std::int32_t width, std::int32_t height) {
  if (width <= 0 || height <= 0) {
    throw Error(Error::Code::InvalidArgument, "alignFace: output extents must be positive");
  }
  if (source.planeCount != 1) {
    throw Error(Error::Code::UnsupportedFormat,
                "alignFace: a face crop needs a single-plane image");
  }
  const ViewCheck check = checkView(source);
  if (!check.ok()) {
    throw Error(Error::Code::InvalidArgument,
                "alignFace: " + std::string(toString(check.issue)));
  }
  if (source.format != PixelFormat::Gray8 && source.format != PixelFormat::RGB888 &&
      source.format != PixelFormat::BGR888 && source.format != PixelFormat::RGBA8888 &&
      source.format != PixelFormat::BGRA8888) {
    throw Error(Error::Code::UnsupportedFormat,
                "alignFace: unsupported source pixel format");
  }
  for (const PointF& point : landmarks) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
      throw Error(Error::Code::InvalidArgument, "alignFace: landmark is non-finite");
    }
  }

  std::array<PointF, 5> target = kArcFaceTemplate;
  const float scaleX = static_cast<float>(width) / 112.0f;
  const float scaleY = static_cast<float>(height) / 112.0f;
  for (PointF& point : target) {
    point.x *= scaleX;
    point.y *= scaleY;
  }
  const Similarity transform = solveSimilarity(landmarks, target);
  const double denominator = transform.a * transform.a + transform.b * transform.b;

  ImageBuffer output = ImageBuffer::alloc(width, height, PixelFormat::RGB888);
  const MutableImageView destination = output.mutableView();
  for (std::int32_t y = 0; y < height; ++y) {
    std::uint8_t* row = destination.planes[0].data +
                       static_cast<std::size_t>(y) * destination.planes[0].rowStride;
    for (std::int32_t x = 0; x < width; ++x) {
      const double dx = x + 0.5 - transform.tx;
      const double dy = y + 0.5 - transform.ty;
      const double sx = (transform.a * dx + transform.b * dy) / denominator;
      const double sy = (-transform.b * dx + transform.a * dy) / denominator;
      const Rgb pixel = sampleBilinear(source, sx - 0.5, sy - 0.5);
      std::uint8_t* out = row + static_cast<std::size_t>(x) * 3;
      out[0] = static_cast<std::uint8_t>(std::clamp(std::lround(pixel.r), 0L, 255L));
      out[1] = static_cast<std::uint8_t>(std::clamp(std::lround(pixel.g), 0L, 255L));
      out[2] = static_cast<std::uint8_t>(std::clamp(std::lround(pixel.b), 0L, 255L));
    }
  }
  return output;
}

}  // namespace nitro_onnx::vision
