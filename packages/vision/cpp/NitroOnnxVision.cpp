#include "NitroOnnxVision.hpp"

#include <memory>
#include <string>

#include "DetectorObject.hpp"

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

}  // namespace margelo::nitro::onnx::vision
