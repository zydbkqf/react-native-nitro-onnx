#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <atomic>

#include "nitro_onnx/vision/error.hpp"
#include "nitro_onnx/vision/frame_info.hpp"

namespace {
namespace nv = nitro_onnx::vision;

struct Sample {
  std::uint8_t bytes[3];
};

std::shared_ptr<const nv::ImageBuffer> makeStrip() {
  auto buffer = std::make_shared<nv::ImageBuffer>(nv::ImageBuffer::alloc(2, 3, nv::PixelFormat::RGB888, 1));
  auto view = buffer->mutableView();
  for (std::int32_t y = 0; y < 3; ++y) {
    for (std::int32_t x = 0; x < 2; ++x) {
      std::uint8_t* pixel = view.planes[0].data + static_cast<std::size_t>(y) * view.planes[0].rowStride +
                            static_cast<std::size_t>(x) * view.planes[0].pixelStride;
      // Unique colour per source pixel: (x, y, 255) in R, G, B.
      pixel[0] = static_cast<std::uint8_t>(x);
      pixel[1] = static_cast<std::uint8_t>(y);
      pixel[2] = 255;
    }
  }
  return buffer;
}

void expectPixel(const nv::ImageView& view, std::int32_t x, std::int32_t y,
                 std::uint8_t r, std::uint8_t g) {
  const std::uint8_t* pixel = view.planes[0].data +
                              static_cast<std::size_t>(y) * view.planes[0].rowStride +
                              static_cast<std::size_t>(x) * view.planes[0].pixelStride;
  if (pixel[0] != r || pixel[1] != g) {
    throw std::runtime_error("orientation produced the wrong pixel at " + std::to_string(x) + "," +
                             std::to_string(y) + ": got " + std::to_string(pixel[0]) + "/" +
                             std::to_string(pixel[1]));
  }
}

void testOrientations() {
  auto buffer = makeStrip();
  auto image = nv::nativeImage(buffer);

  nv::FrameInfo up;
  up.image = image;
  auto upright = nv::orientFrame(up);
  if (upright.image.get() != image.get()) {
    throw std::runtime_error("Up orientation copied the frame");
  }

  nv::FrameInfo rotated;
  rotated.image = image;
  rotated.orientation = nv::FrameOrientation::Rotate90;
  auto r90 = nv::orientFrame(rotated);
  if (r90.view.width != 3 || r90.view.height != 2) {
    throw std::runtime_error("Rotate90 did not swap extents");
  }
  // (0,0)->(2,0), (0,2)->(0,0), (1,0)->(2,1) under clockwise rotation.
  expectPixel(r90.view, 2, 0, 0, 0);
  expectPixel(r90.view, 0, 0, 0, 2);
  expectPixel(r90.view, 2, 1, 1, 0);

  rotated.orientation = nv::FrameOrientation::Rotate180;
  auto r180 = nv::orientFrame(rotated);
  if (r180.view.width != 2 || r180.view.height != 3) {
    throw std::runtime_error("Rotate180 changed extents");
  }
  expectPixel(r180.view, 1, 2, 0, 0);
  expectPixel(r180.view, 0, 0, 1, 2);

  rotated.orientation = nv::FrameOrientation::Rotate270;
  auto r270 = nv::orientFrame(rotated);
  if (r270.view.width != 3 || r270.view.height != 2) {
    throw std::runtime_error("Rotate270 did not swap extents");
  }
  // (0,0)->(0,1), (0,2)->(2,1), (1,0)->(0,0).
  expectPixel(r270.view, 0, 1, 0, 0);
  expectPixel(r270.view, 2, 1, 0, 2);
  expectPixel(r270.view, 0, 0, 1, 0);

  rotated.orientation = nv::FrameOrientation::FlipHorizontal;
  auto flip = nv::orientFrame(rotated);
  expectPixel(flip.view, 0, 0, 1, 0);
  expectPixel(flip.view, 1, 0, 0, 0);

  rotated.orientation = nv::FrameOrientation::FlipVertical;
  auto flipV = nv::orientFrame(rotated);
  if (flipV.view.width != 2 || flipV.view.height != 3) {
    throw std::runtime_error("FlipVertical changed extents");
  }
  // (0,0)->(0,2), (1,2)->(1,0).
  expectPixel(flipV.view, 0, 0, 0, 2);
  expectPixel(flipV.view, 1, 2, 1, 0);

  rotated.orientation = nv::FrameOrientation::Transpose;
  auto transpose = nv::orientFrame(rotated);
  if (transpose.view.width != 3 || transpose.view.height != 2) {
    throw std::runtime_error("Transpose did not swap extents");
  }
  expectPixel(transpose.view, 0, 0, 0, 0);
  expectPixel(transpose.view, 1, 0, 0, 1);
  expectPixel(transpose.view, 0, 1, 1, 0);

  rotated.orientation = nv::FrameOrientation::Transverse;
  auto transverse = nv::orientFrame(rotated);
  if (transverse.view.width != 3 || transverse.view.height != 2) {
    throw std::runtime_error("Transverse did not swap extents");
  }
  // Anti-diagonal mirror: the 3x2 result reads source columns right-to-left.
  expectPixel(transverse.view, 0, 0, 1, 2);
  expectPixel(transverse.view, 1, 0, 1, 1);
  expectPixel(transverse.view, 2, 1, 0, 0);
}

void testOrientedCrop() {
  auto buffer = makeStrip();
  auto image = nv::nativeImage(buffer);
  nv::FrameInfo frame;
  frame.image = image;
  frame.orientation = nv::FrameOrientation::Rotate90;
  auto oriented = nv::orientFrame(frame);

  nv::PreprocessOptions options;
  options.outputWidth = 2;
  options.outputHeight = 1;
  options.padValue = 0;
  // The crop is in upright coordinates: the top row of the rotated 3x2 frame.
  options.crop = nv::BoxF{0.0f, 0.0f, 2.0f, 1.0f};
  auto plan = nv::PreprocessPlan::compile(oriented.view, nv::framePreprocessOptions(frame, options));
  if (plan.geometry().sourceWidth() != 3 || plan.geometry().sourceHeight() != 2) {
    throw std::runtime_error("geometry did not see the upright frame");
  }
  auto out = plan.apply(oriented.view);
  expectPixel(out.view(), 0, 0, 0, 2);
  expectPixel(out.view(), 1, 0, 0, 1);
}

void testYuvOrientationRejected() {
  auto buffer = std::make_shared<nv::ImageBuffer>(nv::ImageBuffer::alloc(4, 4, nv::PixelFormat::NV12, 2));
  nv::FrameInfo frame;
  frame.image = nv::nativeImage(buffer);
  frame.orientation = nv::FrameOrientation::Rotate90;
  frame.yuv = nv::YuvMatrix{};
  try {
    nv::orientFrame(frame);
    throw std::runtime_error("oriented YUV was accepted");
  } catch (const nv::Error& error) {
    if (error.code() != nv::Error::Code::UnsupportedOperation) {
      throw;
    }
  }
}

void testExternalOwnerLifetime() {
  auto source = makeStrip();
  auto owner = std::make_shared<int>(7);
  std::weak_ptr<int> watch = owner;
  auto image = nv::nativeImage(source->view(), owner, nv::PixelHosting::Native);
  owner.reset();
  if (watch.expired()) {
    throw std::runtime_error("native image did not retain its external owner");
  }
  image.reset();
  if (!watch.expired()) {
    throw std::runtime_error("native image released its external owner too late");
  }
}

void testConcurrentPlan() {
  auto source = makeStrip();
  auto plan = nv::PreprocessPlan::compile(source->view(), nv::PreprocessOptions{
      nv::ResizeMode::Stretch, 4, 4, std::nullopt, nv::Interpolation::Nearest,
      nv::PixelFormat::RGB888, 0, std::nullopt});
  std::atomic<bool> failed{false};
  std::vector<std::thread> workers;
  for (int i = 0; i < 4; ++i) {
    workers.emplace_back([&] {
      try {
        for (int round = 0; round < 20; ++round) {
          auto dst = plan.applyToTensor(source->view());
          const float* values = static_cast<const float*>(dst.data());
          if (values == nullptr || dst.byteSize() != 4 * 4 * 3 * sizeof(float)) {
            failed = true;
          }
        }
      } catch (...) {
        failed = true;
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  if (failed) {
    throw std::runtime_error("concurrent use of one plan failed");
  }
}

void testMissingImage() {
  nv::FrameInfo frame;
  try {
    nv::orientFrame(frame);
    throw std::runtime_error("missing image was accepted");
  } catch (const nv::Error& error) {
    if (error.code() != nv::Error::Code::InvalidArgument) {
      throw;
    }
  }
}
}  // namespace

int main() {
  try {
    testOrientations();
    testOrientedCrop();
    testYuvOrientationRejected();
    testExternalOwnerLifetime();
    testConcurrentPlan();
    testMissingImage();
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << "\n";
    return 1;
  }
  std::cout << "RESULT OK\n";
  return 0;
}
