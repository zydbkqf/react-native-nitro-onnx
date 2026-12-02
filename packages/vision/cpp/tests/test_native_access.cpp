#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/vision.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <variant>
#include <vector>

#include "nitro_onnx/core/native_api_version.hpp"

using namespace nitro_onnx;
using namespace nitro_onnx::vision;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

// One deterministic picture with a diagonal gradient plus a few hard edges: a
// flat field would hide a wrong tap position, and a pure gradient would hide a
// swapped channel.
std::shared_ptr<ImageBuffer> makeSource(std::int32_t width, std::int32_t height) {
  auto buffer = std::make_shared<ImageBuffer>(ImageBuffer::alloc(width, height, PixelFormat::RGB888));
  MutableImageView view = buffer->mutableView();
  std::uint8_t* row = view.planes[0].data;
  for (std::int32_t y = 0; y < height; ++y) {
    std::uint8_t* pixel = row + static_cast<std::size_t>(y) * view.planes[0].rowStride;
    for (std::int32_t x = 0; x < width; ++x) {
      pixel[0] = static_cast<std::uint8_t>((x * 17 + y * 5) & 0xFF);
      pixel[1] = static_cast<std::uint8_t>((x * 3 + y * 29) & 0xFF);
      pixel[2] = static_cast<std::uint8_t>(((x & 3) == 0 || (y & 7) == 0) ? 250 : 10);
      pixel += view.planes[0].pixelStride;
    }
  }
  return buffer;
}

PreprocessPlan compilePlan(const ImageView& source, std::int32_t outWidth, std::int32_t outHeight,
                           TensorLayout layout) {
  PreprocessOptions options;
  options.resizeMode = ResizeMode::Stretch;
  options.outputWidth = outWidth;
  options.outputHeight = outHeight;
  options.interpolation = Interpolation::Bilinear;
  options.outputFormat = PixelFormat::RGB888;
  options.layout = layout;
  options.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
  options.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};
  return PreprocessPlan::compile(source, options);
}

void testProcessMatchesPlanBytes() {
  auto source = makeSource(37, 23);
  const PreprocessPlan plan = compilePlan(source->view(), 15, 9, TensorLayout::NCHW);

  TensorBuffer expected = plan.applyToTensor(source->view());
  auto pipeline = nativePipeline(plan);
  auto image = nativeImage(source);

  check(pipeline != nullptr && pipeline->usable(), "handle over a compiled plan is usable");
  check(pipeline->output().byteSize == expected.byteSize(), "handle reports the plan's byte size");
  check(image != nullptr && image->hosting() == PixelHosting::Native, "native image by default");
  check(image->view().width == 37 && image->view().height == 23, "handle carries the source extent");

  TensorBuffer actual = TensorBuffer::alloc(plan.output().shape, core::DType::Float32);
  const core::NativeStatus status = pipeline->process(*image, actual);
  check(core::succeeded(std::get_if<core::NativeError>(&status)), "process reports success");
  check(actual.byteSize() == expected.byteSize(), "dst byte size matches");
  check(std::memcmp(actual.data(), expected.data(), expected.byteSize()) == 0,
        "handle output is byte-identical to plan.applyToTensor");
}

void testUncompiledPlanFails() {
  auto pipeline = nativePipeline(PreprocessPlan{});
  check(pipeline != nullptr, "handle exists even without a plan");
  check(!pipeline->usable(), "uncompiled plan is reported unusable");

  auto source = makeSource(8, 6);
  auto image = nativeImage(source);
  TensorBuffer dst = TensorBuffer::alloc({1, 3, 4, 4}, core::DType::Float32);
  const core::NativeStatus status = pipeline->process(*image, dst);
  const core::NativeError* error = std::get_if<core::NativeError>(&status);
  check(error != nullptr, "uncompiled plan fails instead of reading garbage");
  check(error != nullptr && error->code == core::Error::Code::InvalidArgument,
        "uncompiled plan reports InvalidArgument");
  check(error != nullptr && error->message.find("not compiled") != std::string::npos,
        "message says why");
}

void testMismatchedDstFails() {
  auto source = makeSource(8, 6);
  const PreprocessPlan plan = compilePlan(source->view(), 4, 4, TensorLayout::NCHW);
  auto pipeline = nativePipeline(plan);
  auto image = nativeImage(source);

  TensorBuffer tooSmall = TensorBuffer::alloc({1, 3, 2, 2}, core::DType::Float32);
  const core::NativeStatus status = pipeline->process(*image, tooSmall);
  const core::NativeError* error = std::get_if<core::NativeError>(&status);
  check(error != nullptr && error->code == core::Error::Code::InvalidArgument,
        "dst with the wrong shape is InvalidArgument, not a partial write");
  check(error != nullptr && error->message.find("[1,3,4,4]") != std::string::npos,
        "message names the expected shape");
}

void testRetainedImageKeepsOwner() {
  auto source = makeSource(9, 7);
  auto owner = std::make_shared<int>(42);
  auto image = nativeImage(source->view(), owner, PixelHosting::Host);
  check(image != nullptr, "retained image is created");
  check(image->hosting() == PixelHosting::Host, "hosted pixels are labelled");
  check(owner.use_count() >= 2, "owner is retained by the handle");
  check(nativeImage(source->view(), nullptr, PixelHosting::Host) == nullptr,
        "no owner, no owning handle");
  check(nativeImage(std::shared_ptr<const ImageBuffer>{}) == nullptr, "null buffer, null handle");
}

void testSharedPlanRunsConcurrently() {
  auto source = makeSource(64, 48);
  const PreprocessPlan plan = compilePlan(source->view(), 32, 32, TensorLayout::NCHW);
  auto pipeline = nativePipeline(plan);
  auto image = nativeImage(source);

  TensorBuffer baseline = plan.applyToTensor(source->view());
  const std::size_t bytes = baseline.byteSize();
  const std::vector<std::int64_t> shape = plan.output().shape;

  std::vector<int> mismatches(4, 0);
  std::vector<std::thread> threads;
  for (int worker = 0; worker < 4; ++worker) {
    threads.emplace_back([&, worker] {
      TensorBuffer dst = TensorBuffer::alloc(shape, core::DType::Float32);
      for (int round = 0; round < 12; ++round) {
        const core::NativeStatus status = pipeline->process(*image, dst);
        if (std::get_if<core::NativeError>(&status) != nullptr ||
            std::memcmp(dst.data(), baseline.data(), bytes) != 0) {
          ++mismatches[static_cast<std::size_t>(worker)];
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (int worker = 0; worker < 4; ++worker) {
    check(mismatches[static_cast<std::size_t>(worker)] == 0,
          "worker " + std::to_string(worker) + " matches the baseline on every round");
  }
}

void testVersionIsPresent() {
  const char* version = nativeApiVersion();
  check(version != nullptr && std::strlen(version) > 0, "vision native api version is present");
  check(version != nullptr && std::strcmp(version, core::nativeApiVersion()) == 0,
        "vision reports the version from core's package.json");
}

}  // namespace

int main() {
  testProcessMatchesPlanBytes();
  testUncompiledPlanFails();
  testMismatchedDstFails();
  testRetainedImageKeepsOwner();
  testSharedPlanRunsConcurrently();
  testVersionIsPresent();

  if (failures == 0) {
    std::printf("OK: vision native access checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "%d check(s) failed\n", failures);
  return 1;
}
