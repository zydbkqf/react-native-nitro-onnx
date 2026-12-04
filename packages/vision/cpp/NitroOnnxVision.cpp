#include "NitroOnnxVision.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

#include "error_wire.hpp"

#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "DetectorObject.hpp"
#include "FaceRecognizerObject.hpp"
#include "ImageEmbedderObject.hpp"
#include "OcrObject.hpp"
#include "QuadObject.hpp"
#include "SegmenterObject.hpp"
#include "VisionDecode.hpp"
#include "VisionIo.hpp"

#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/warp.hpp"

namespace margelo::nitro::onnx::vision {

namespace nv = nitro_onnx::vision;

namespace {

bool finiteFloat(double value) {
  return std::isfinite(value) && std::abs(value) <= static_cast<double>(FLT_MAX);
}

// Shared by both quad factories so a box that collapses or underflows after the
// float cast cannot produce a degenerate quad.
void requireQuadArea(const std::array<nv::PointF, 4>& quad, const std::string& error) {
  double twiceArea = 0.0;
  for (std::size_t i = 0; i < 4; ++i) {
    const auto& a = quad[i];
    const auto& b = quad[(i + 1) % 4];
    twiceArea += static_cast<double>(a.x) * b.y - static_cast<double>(b.x) * a.y;
  }
  if (!(std::abs(twiceArea) >= 1e-4)) {
    throw std::invalid_argument(error);
  }
}

}  // namespace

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

std::shared_ptr<HybridQuadSpec> NitroOnnxVision::createQuad(const std::vector<Point>& points) {
  if (points.size() != 4) {
    throw std::invalid_argument("createQuad: exactly four points are required");
  }
  std::array<nv::PointF, 4> quad{};
  for (std::size_t i = 0; i < points.size(); ++i) {
    if (!finiteFloat(points[i].x) || !finiteFloat(points[i].y)) {
      throw std::invalid_argument(
          "createQuad: point coordinate is non-finite or outside the float range");
    }
    quad[i] = {static_cast<float>(points[i].x), static_cast<float>(points[i].y)};
  }
  requireQuadArea(quad, "createQuad: the four points enclose no area");
  return std::make_shared<QuadObject>(quad);
}

std::shared_ptr<HybridQuadSpec> NitroOnnxVision::createQuadFromBox(
    const Box& box, std::optional<BoxOrigin> origin) {
  if (!finiteFloat(box.x) || !finiteFloat(box.y) || !finiteFloat(box.width) ||
      !finiteFloat(box.height) || box.width <= 0.0 || box.height <= 0.0) {
    throw std::invalid_argument(
        "createQuadFromBox: x/y, width and height must be finite and within the float range");
  }
  const bool centred = origin.value_or(BoxOrigin::TOP_LEFT) == BoxOrigin::CENTER;
  const double left = centred ? box.x - box.width * 0.5 : box.x;
  const double top = centred ? box.y - box.height * 0.5 : box.y;
  const double right = left + box.width;
  const double bottom = top + box.height;
  if (!finiteFloat(left) || !finiteFloat(top) || !finiteFloat(right) || !finiteFloat(bottom)) {
    throw std::invalid_argument(
        "createQuadFromBox: a corner overflows the float range");
  }
  std::array<nv::PointF, 4> quad = {
      nv::PointF{static_cast<float>(left), static_cast<float>(top)},
      nv::PointF{static_cast<float>(right), static_cast<float>(top)},
      nv::PointF{static_cast<float>(right), static_cast<float>(bottom)},
      nv::PointF{static_cast<float>(left), static_cast<float>(bottom)},
  };
  requireQuadArea(
      quad, "createQuadFromBox: the box encloses no area after conversion to float");
  return std::make_shared<QuadObject>(quad);
}

std::shared_ptr<HybridSegmenterSpec> NitroOnnxVision::createSegmenter() {
  auto segmenter = std::make_shared<SegmenterObject>();
  return std::shared_ptr<HybridSegmenterSpec>(segmenter);
}

std::shared_ptr<HybridImageEmbedderSpec> NitroOnnxVision::createImageEmbedder() {
  return std::make_shared<ImageEmbedderObject>();
}

std::shared_ptr<HybridFaceRecognizerSpec> NitroOnnxVision::createFaceRecognizer() {
  return std::make_shared<FaceRecognizerObject>();
}

std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> NitroOnnxVision::rectifyDocument(
    const std::shared_ptr<HybridImageSpec>& image,
    const std::shared_ptr<HybridQuadSpec>& quad,
    const std::optional<RectifyOptions>& options) {
  if (image == nullptr) {
    return wire::rejectedNormalized<std::shared_ptr<HybridImageSpec>>(
        std::make_exception_ptr(std::invalid_argument("rectifyDocument: image is null")));
  }
  const auto concrete = std::dynamic_pointer_cast<ImageObject>(image);
  if (concrete == nullptr) {
    return wire::rejectedNormalized<std::shared_ptr<HybridImageSpec>>(std::make_exception_ptr(
        std::invalid_argument("rectifyDocument: image was not created by this module")));
  }
  const auto quadObject = std::dynamic_pointer_cast<QuadObject>(quad);
  if (quadObject == nullptr) {
    return wire::rejectedNormalized<std::shared_ptr<HybridImageSpec>>(std::make_exception_ptr(
        std::invalid_argument("rectifyDocument: quad was not created by this module")));
  }
  nitro_onnx::vision::Quad nativeQuad{};
  const auto& points = quadObject->points();
  for (int i = 0; i < 4; ++i) {
    if (!std::isfinite(points[i].x) || !std::isfinite(points[i].y)) {
      return wire::rejectedNormalized<std::shared_ptr<HybridImageSpec>>(std::make_exception_ptr(
          std::invalid_argument("rectifyDocument: quad carries a non-finite corner")));
    }
    nativeQuad[i] = points[i];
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
    return wire::rejectedNormalized<std::shared_ptr<HybridImageSpec>>(
        std::make_exception_ptr(std::invalid_argument(error.what())));
  }

  return wire::asyncWire<std::shared_ptr<HybridImageSpec>>(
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
    return wire::rejectedNormalized<std::shared_ptr<HybridImageSpec>>(
        std::make_exception_ptr(std::invalid_argument("decodeFromFile: path is empty")));
  }
  return wire::asyncWire<std::shared_ptr<HybridImageSpec>>([path]() {
    const std::vector<std::uint8_t> bytes = readFileBytes(path);
    return std::shared_ptr<HybridImageSpec>(imageFromBytes(bytes));
  });
}

std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> NitroOnnxVision::decodeFromBytes(
    const std::shared_ptr<ArrayBuffer>& bytes) {
  if (bytes == nullptr || bytes->size() == 0) {
    return wire::rejectedNormalized<std::shared_ptr<HybridImageSpec>>(
        std::make_exception_ptr(std::invalid_argument("decodeFromBytes: bytes are empty")));
  }
  // Copy here, on the JS thread: the worker may not touch JS-owned memory, and
  // the decode itself does not need the ArrayBuffer to stay alive.
  std::vector<std::uint8_t> staged(bytes->size());
  std::memcpy(staged.data(), bytes->data(), staged.size());
  return wire::asyncWire<std::shared_ptr<HybridImageSpec>>(
      [bytes = std::move(staged)]() {
        return std::shared_ptr<HybridImageSpec>(imageFromBytes(bytes));
      });
}

}  // namespace margelo::nitro::onnx::vision
