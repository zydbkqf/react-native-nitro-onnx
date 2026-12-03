#include "NitroOnnxVision.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "DetectorObject.hpp"
#include "OcrObject.hpp"
#include "SegmenterObject.hpp"
#include "VisionDecode.hpp"
#include "VisionIo.hpp"

#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/warp.hpp"

namespace margelo::nitro::onnx::vision {

namespace nv = nitro_onnx::vision;

std::string NitroOnnxVision::getVersion() {
  // The packages are released together, so the core native API version and this
  // package's version are the same string by construction.
  const char* version = nv::nativeApiVersion();
  return version == nullptr ? std::string() : std::string(version);
}

std::shared_ptr<HybridDetectorSpec> NitroOnnxVision::createDetector() {
  auto detector = std::make_shared<DetectorObject>();
  return std::shared_ptr<HybridDetectorSpec>(detector);
}

std::shared_ptr<HybridOcrSpec> NitroOnnxVision::createOcr() {
  auto ocr = std::make_shared<OcrObject>();
  return std::shared_ptr<HybridOcrSpec>(ocr);
}

std::shared_ptr<HybridSegmenterSpec> NitroOnnxVision::createSegmenter() {
  auto segmenter = std::make_shared<SegmenterObject>();
  return std::shared_ptr<HybridSegmenterSpec>(segmenter);
}

std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> NitroOnnxVision::rectifyDocument(
    const std::shared_ptr<HybridImageSpec>& image, const Quad& quad,
    const std::optional<RectifyOptions>& options) {
  if (image == nullptr) {
    return Promise<std::shared_ptr<HybridImageSpec>>::rejected(
        std::make_exception_ptr(std::invalid_argument("rectifyDocument: image is null")));
  }
  const auto concrete = std::dynamic_pointer_cast<ImageObject>(image);
  if (concrete == nullptr) {
    return Promise<std::shared_ptr<HybridImageSpec>>::rejected(std::make_exception_ptr(
        std::invalid_argument("rectifyDocument: image was not created by this module")));
  }
  nitro_onnx::vision::Quad nativeQuad{};
  double values[8] = {quad.x0, quad.y0, quad.x1, quad.y1,
                      quad.x2, quad.y2, quad.x3, quad.y3};
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(values[i * 2]) || !std::isfinite(values[i * 2 + 1])) {
      return Promise<std::shared_ptr<HybridImageSpec>>::rejected(std::make_exception_ptr(
          std::invalid_argument("rectifyDocument: quad carries a non-finite corner")));
    }
    nativeQuad[i] = {static_cast<float>(values[i * 2]), static_cast<float>(values[i * 2 + 1])};
  }

  const auto extent = [](const std::optional<double>& value, double fallback,
                         const char* name) {
    if (!value.has_value()) {
      return std::max(1, static_cast<std::int32_t>(std::lround(fallback)));
    }
    if (!std::isfinite(*value) || *value < 1.0 ||
        *value > static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
        *value != std::trunc(*value)) {
      throw std::invalid_argument(std::string(name) + " must be a positive integer");
    }
    return static_cast<std::int32_t>(*value);
  };
  const auto distance = [](const nv::PointF& a, const nv::PointF& b) {
    return std::hypot(static_cast<double>(b.x - a.x), static_cast<double>(b.y - a.y));
  };
  const double fallbackWidth =
      std::max(distance(nativeQuad[0], nativeQuad[1]), distance(nativeQuad[3], nativeQuad[2]));
  const double fallbackHeight =
      std::max(distance(nativeQuad[0], nativeQuad[3]), distance(nativeQuad[1], nativeQuad[2]));
  RectifyOptions effective = options.value_or(RectifyOptions{});
  std::int32_t width = 0;
  std::int32_t height = 0;
  try {
    width = extent(effective.width, fallbackWidth, "width");
    height = extent(effective.height, fallbackHeight, "height");
  } catch (const std::exception& error) {
    return Promise<std::shared_ptr<HybridImageSpec>>::rejected(
        std::make_exception_ptr(std::invalid_argument(error.what())));
  }

  return Promise<std::shared_ptr<HybridImageSpec>>::async(
      [concrete, nativeQuad, width, height]() {
        nitro_onnx::vision::WarpImageOptions warp;
        warp.width = width;
        warp.height = height;
        auto buffer = std::make_shared<nv::ImageBuffer>(
            nitro_onnx::vision::warpQuadToImage(concrete->view(), nativeQuad, warp));
        return std::shared_ptr<HybridImageSpec>(std::make_shared<ImageObject>(std::move(buffer)));
      });
}

std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> NitroOnnxVision::decodeFromFile(
    const std::string& path) {
  if (path.empty()) {
    return Promise<std::shared_ptr<HybridImageSpec>>::rejected(
        std::make_exception_ptr(std::invalid_argument("decodeFromFile: path is empty")));
  }
  return Promise<std::shared_ptr<HybridImageSpec>>::async([path]() {
    const std::vector<std::uint8_t> bytes = readFileBytes(path);
    return std::shared_ptr<HybridImageSpec>(imageFromBytes(bytes));
  });
}

std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> NitroOnnxVision::decodeFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes) {
  if (bytes == nullptr || bytes->size() == 0) {
    return Promise<std::shared_ptr<HybridImageSpec>>::rejected(
        std::make_exception_ptr(std::invalid_argument("decodeFromBytes: bytes are empty")));
  }
  // Copy here, on the JS thread: the worker may not touch JS-owned memory, and
  // the decode itself does not need the ArrayBuffer to stay alive.
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return Promise<std::shared_ptr<HybridImageSpec>>::async(
      [bytes = std::move(staged)]() {
        return std::shared_ptr<HybridImageSpec>(imageFromBytes(bytes));
      });
}

}  // namespace margelo::nitro::onnx::vision
