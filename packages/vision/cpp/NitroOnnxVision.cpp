#include "NitroOnnxVision.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "DetectorObject.hpp"
#include "OcrObject.hpp"
#include "VisionDecode.hpp"
#include "VisionIo.hpp"

#include "nitro_onnx/vision/native_access.hpp"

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
