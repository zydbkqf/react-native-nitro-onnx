#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/vision.hpp"

using namespace nitro_onnx::vision;

namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::duration duration) {
  return std::chrono::duration<double, std::milli>(duration).count();
}

struct Case {
  const char* label;
  std::int32_t width;
  std::int32_t height;
  PixelFormat format;
  std::int32_t output;
};

// A 4:2:0 or packed source with a gradient large enough that the sampler cannot
// shortcut on repetition, plus a little chroma structure so the YUV path does
// real work.
ImageBuffer makeSource(std::int32_t width, std::int32_t height, PixelFormat format) {
  ImageBuffer buffer = ImageBuffer::alloc(width, height, format);
  auto view = buffer.mutableView();
  const auto& plane0 = view.planes[0];
  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      std::uint8_t* pixel = plane0.data + static_cast<std::size_t>(y) * plane0.rowStride +
                            static_cast<std::size_t>(x) * plane0.pixelStride;
      const std::uint8_t pattern = static_cast<std::uint8_t>((x + y * 3) & 0xFF);
      for (std::int32_t c = 0; c < static_cast<std::int32_t>(plane0.pixelStride); ++c) {
        pixel[c] = static_cast<std::uint8_t>(pattern + c * 37);
      }
    }
  }
  for (std::uint8_t planeIndex = 1; planeIndex < view.planeCount; ++planeIndex) {
    const auto& plane = view.planes[planeIndex];
    for (std::int32_t y = 0; y < plane.height; ++y) {
      for (std::int32_t x = 0; x < plane.width; ++x) {
        std::uint8_t* sample = plane.data + static_cast<std::size_t>(y) * plane.rowStride +
                              static_cast<std::size_t>(x) * plane.pixelStride;
        for (std::int32_t c = 0; c < static_cast<std::int32_t>(plane.pixelStride); ++c) {
          sample[c] = static_cast<std::uint8_t>((x * 5 + y * 7 + c * 61) & 0xFF);
        }
      }
    }
  }
  return buffer;
}

// Memory ceiling: one read of the source and one write of the tensor, which is
// the least traffic any fused kernel can get away with.
double memoryCeilingMilliseconds(std::size_t bytes, std::size_t iterations,
                                 std::size_t* outBytes) {
  std::vector<std::uint8_t> source(bytes, 1);
  std::vector<std::uint8_t> destination(bytes, 2);
  for (std::size_t i = 0; i < 5; ++i) {
    std::memcpy(destination.data(), source.data(), bytes);
  }
  const auto start = Clock::now();
  for (std::size_t i = 0; i < iterations; ++i) {
    std::memcpy(destination.data(), source.data(), bytes);
  }
  *outBytes = bytes * iterations;
  return milliseconds(Clock::now() - start) / static_cast<double>(iterations);
}

double percentile(const std::vector<double>& sorted, double fraction) {
  if (sorted.empty()) {
    return 0.0;
  }
  const std::size_t index =
      std::min(sorted.size() - 1, static_cast<std::size_t>(fraction * sorted.size()));
  return sorted[index];
}

void runCase(const Case& benchCase) {
  ImageBuffer source = makeSource(benchCase.width, benchCase.height, benchCase.format);

  PreprocessOptions options;
  options.resizeMode = ResizeMode::Fit;
  options.outputWidth = benchCase.output;
  options.outputHeight = benchCase.output;
  options.outputFormat = PixelFormat::RGB888;
  options.interpolation = Interpolation::Bilinear;
  options.layout = TensorLayout::NCHW;
  options.normalize.scale = 1.0f / 255.0f;
  options.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
  options.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};
  if (isSubsampled(describe(benchCase.format))) {
    options.colorMatrix = YuvMatrix{ColorSpace::BT709, ColorRange::Limited};
  }

  // Cold start: compile plus the first call, including thread pool warm-up.
  const auto compileStart = Clock::now();
  const PreprocessPlan plan = PreprocessPlan::compile(source.view(), options);
  TensorBuffer tensor = plan.applyToTensor(source.view());
  const double coldMilliseconds = milliseconds(Clock::now() - compileStart);

  const ImageOutputSpec& output = plan.output();
  tensor = TensorBuffer::alloc(output.shape, nitro_onnx::core::DType::Float32);

  constexpr std::size_t kWarmup = 10;
  constexpr std::size_t kIterations = 60;
  for (std::size_t i = 0; i < kWarmup; ++i) {
    plan.applyToTensor(source.view(), tensor);
  }

  std::vector<double> samples;
  samples.reserve(kIterations);
  for (std::size_t i = 0; i < kIterations; ++i) {
    const auto start = Clock::now();
    plan.applyToTensor(source.view(), tensor);
    samples.push_back(milliseconds(Clock::now() - start));
  }
  std::vector<double> sorted = samples;
  std::sort(sorted.begin(), sorted.end());

  const std::size_t sourceBytes =
      static_cast<std::size_t>(benchCase.width) * benchCase.height *
      bytesPerSample(describe(benchCase.format).planes[0]);
  std::size_t copyBytes = 0;
  const double copyMilliseconds =
      memoryCeilingMilliseconds(sourceBytes + output.byteSize, kIterations, &copyBytes);

  const double medianMilliseconds = percentile(sorted, 0.50);
  const double megapixelsPerSecond =
      medianMilliseconds > 0.0
          ? (static_cast<double>(benchCase.output) * benchCase.output / 1.0e6) /
                (medianMilliseconds / 1000.0)
          : 0.0;

  std::printf(
      "%-10s %4dx%-4d %-9s -> %3d | p50 %7.3f ms  p95 %7.3f ms  max %7.3f ms  "
      "cold %7.3f ms  %6.1f MP/s  memcpy %6.3f ms (%.0f%% of ceiling)\n",
      benchCase.label, benchCase.width, benchCase.height, toString(benchCase.format),
      benchCase.output, medianMilliseconds, percentile(sorted, 0.95), sorted.back(),
      coldMilliseconds, megapixelsPerSecond, copyMilliseconds,
      copyMilliseconds > 0.0 ? 100.0 * medianMilliseconds / copyMilliseconds : 0.0);
}

}  // namespace

int main() {
  const Case cases[] = {
      {"1080p", 1920, 1080, PixelFormat::RGBA8888, 640},
      {"4K", 3840, 2160, PixelFormat::RGBA8888, 640},
      {"4K", 3840, 2160, PixelFormat::RGBA8888, 224},
      {"1080p", 1920, 1080, PixelFormat::NV12, 640},
      {"1080p", 1920, 1080, PixelFormat::I420, 640},
      {"4K", 3840, 2160, PixelFormat::NV12, 640},
      {"720p", 1280, 720, PixelFormat::BGRA8888, 300},
      {"odd", 500, 375, PixelFormat::I420, 224},
  };
  for (const Case& benchCase : cases) {
    runCase(benchCase);
  }
  return 0;
}
