#include <cmath>
#include <limits>
#include <cstdio>
#include <vector>

#include "nitro_onnx/vision/error.hpp"
#include "nitro_onnx/vision/warp.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* message) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
  }
}

bool near(float a, float b, float tolerance = 1e-4f) { return std::fabs(a - b) <= tolerance; }

nitro_onnx::vision::ImageBuffer makeImage(int width, int height) {
  auto image = nitro_onnx::vision::ImageBuffer::alloc(width, height,
                                                     nitro_onnx::vision::PixelFormat::RGB888);
  auto view = image.mutableView();
  for (int y = 0; y < height; ++y) {
    std::uint8_t* row = view.planes[0].data + y * view.planes[0].rowStride;
    for (int x = 0; x < width; ++x) {
      std::uint8_t* p = row + x * view.planes[0].pixelStride;
      const bool left = x < width / 2;
      p[0] = left ? 255 : 0;
      p[1] = 0;
      p[2] = left ? 0 : 255;
    }
  }
  return image;
}

float at(const nitro_onnx::vision::TensorBuffer& tensor, int channel, int y, int width, int x) {
  const float* data = static_cast<const float*>(tensor.data());
  return data[(channel * tensor.shape()[2] + y) * width + x];
}

}  // namespace

int main() {
  using nitro_onnx::vision::PointF;
  using nitro_onnx::vision::Quad;
  using nitro_onnx::vision::WarpOptions;
  using nitro_onnx::vision::warpQuadToTensor;

  auto image = makeImage(8, 8);
  auto view = image.view();

  // The left half is red, the right half blue. A quad over the left half must
  // sample only red, proving the projective map didn't read across the boundary.
  Quad left = {PointF{0.0f, 0.0f}, PointF{4.0f, 0.0f}, PointF{4.0f, 8.0f}, PointF{0.0f, 8.0f}};
  WarpOptions options;
  options.width = 3;
  options.height = 3;
  options.normalize.scale = 1.0f / 255.0f;
  auto tensor = warpQuadToTensor(view, left, options);
  check(near(at(tensor, 0, 1, 3, 1), 1.0f, 0.02f), "red channel of the left crop");
  check(near(at(tensor, 2, 1, 3, 1), 0.0f, 0.02f), "blue channel of the left crop");

  // A 180-degree corner order over the whole frame reads the opposite edge.
  Quad full = {PointF{0.0f, 0.0f}, PointF{8.0f, 0.0f}, PointF{8.0f, 8.0f}, PointF{0.0f, 8.0f}};
  Quad reversed = {full[2], full[3], full[0], full[1]};
  options.width = 4;
  options.height = 4;
  auto flipped = warpQuadToTensor(view, reversed, options);
  check(near(at(flipped, 0, 1, 4, 0), 0.0f, 0.02f), "180 rotation reads the opposite edge");
  check(near(at(flipped, 2, 1, 4, 0), 1.0f, 0.02f), "rotated crop reads the right half");

  options.width = 3;
  options.height = 3;
  // A trapezoid with genuine perspective (the fourth corner is not the affine
  // prediction) still samples the intended half.
  Quad trapezoid = {PointF{4.0f, 0.0f}, PointF{8.0f, 0.0f}, PointF{8.0f, 8.0f},
                    PointF{6.0f, 8.0f}};
  auto perspective = warpQuadToTensor(view, trapezoid, options);
  check(near(at(perspective, 0, 1, 3, 1), 0.0f, 0.02f), "perspective quad samples the right half");
  check(near(at(perspective, 0, 2, 3, 1), 0.0f, 0.02f), "perspective bottom row stays left");
  check(near(at(perspective, 2, 1, 3, 1), 1.0f, 0.02f), "perspective blue channel");

  // A quad extending past the image edge is clamped, not rejected or read out
  // of bounds.
  Quad outside = {PointF{6.0f, 0.0f}, PointF{10.0f, 0.0f}, PointF{10.0f, 8.0f},
                  PointF{6.0f, 8.0f}};
  auto clipped = warpQuadToTensor(view, outside, options);
  check(near(at(clipped, 2, 1, 3, 1), 1.0f, 0.02f), "out-of-bounds quad clamps to the image");

  // NHWC stores the channels in a different order but the same values.
  options.layout = nitro_onnx::vision::TensorLayout::NHWC;
  auto nhwc = warpQuadToTensor(view, left, options);
  const float* data = static_cast<const float*>(nhwc.data());
  check(near(data[(1 * 3 + 1) * 3 + 0], 1.0f, 0.02f), "NHWC channel order");

  // Normalisation parameters are validated at the boundary so a bad tensor
  // never reaches ONNX Runtime.
  WarpOptions bad = options;
  bad.normalize.scale = std::numeric_limits<float>::quiet_NaN();
  try {
    warpQuadToTensor(view, left, bad);
    check(false, "NaN scale should throw");
  } catch (const nitro_onnx::vision::Error&) {
  }
  bad = options;
  bad.normalize.meanNormalized = {0.0f, std::numeric_limits<float>::infinity(), 0.0f};
  try {
    warpQuadToTensor(view, left, bad);
    check(false, "infinite mean should throw");
  } catch (const nitro_onnx::vision::Error&) {
  }

  // The image form of the same warp must write pixels, not a normalized tensor.
  nitro_onnx::vision::WarpImageOptions imageOptions;
  imageOptions.width = 3;
  imageOptions.height = 3;
  auto corrected = nitro_onnx::vision::warpQuadToImage(view, left, imageOptions);
  check(corrected.width() == 3 && corrected.height() == 3, "rectified image has requested extent");
  auto correctedView = corrected.view();
  bool allRed = true;
  for (int y = 0; y < 3; ++y) {
    const std::uint8_t* row = correctedView.planes[0].data + y * correctedView.planes[0].rowStride;
    for (int x = 0; x < 3; ++x) {
      const std::uint8_t* pixel = row + x * correctedView.planes[0].pixelStride;
      if (!(pixel[0] > 250 && pixel[1] < 5 && pixel[2] < 5)) {
        allRed = false;
      }
    }
  }
  check(allRed, "rectified image samples the quad's red half");

  // A degenerate quad is a caller error, not a blank tensor.
  try {
    Quad degenerate = {PointF{0.0f, 0.0f}, PointF{0.0f, 0.0f}, PointF{0.0f, 0.0f},
                       PointF{0.0f, 0.0f}};
    warpQuadToTensor(view, degenerate, options);
    check(false, "degenerate quad should throw");
  } catch (const nitro_onnx::vision::Error&) {
  }

  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
