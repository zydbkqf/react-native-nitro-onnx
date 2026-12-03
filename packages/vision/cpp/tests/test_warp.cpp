#include <cmath>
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

  // NHWC stores the channels in a different order but the same values.
  options.layout = nitro_onnx::vision::TensorLayout::NHWC;
  auto nhwc = warpQuadToTensor(view, left, options);
  const float* data = static_cast<const float*>(nhwc.data());
  check(near(data[(1 * 3 + 1) * 3 + 0], 1.0f, 0.02f), "NHWC channel order");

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
