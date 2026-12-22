#include "NitroOnnxTabular.hpp"

#include "NitroTabularSession.hpp"
#include "nitro_onnx/core/native_api_version.hpp"

namespace margelo::nitro::onnx::tabular {

NitroOnnxTabular::NitroOnnxTabular() : HybridObject(TAG) {}

std::string NitroOnnxTabular::getVersion() {
  // The packages are released together, so the core native API version and this
  // package's version are the same string by construction.
  const char* version = nitro_onnx::core::nativeApiVersion();
  return version == nullptr ? std::string() : std::string(version);
}

std::shared_ptr<HybridTabularSessionSpec> NitroOnnxTabular::createSession() {
  return std::make_shared<NitroTabularSession>();
}

}  // namespace margelo::nitro::onnx::tabular
