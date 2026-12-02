#include "nitro_onnx/core/environment.hpp"

#include "internal/api.hpp"
#include "internal/env_internal.hpp"

#include <mutex>

namespace nitro_onnx::core::detail {

OrtEnv* envHandle() {
  static OrtEnv* environment = nullptr;
  static std::once_flag once;
  std::call_once(once, [] {
    detail::throwStatus(api().CreateEnv(ORT_LOGGING_LEVEL_WARNING, "nitro_onnx", &environment),
                        Error::Code::InternalError,
                        "create ONNX Runtime environment");
  });
  if (environment == nullptr) {
    throw Error(Error::Code::InternalError, "ONNX Runtime environment is not initialized");
  }
  return environment;
}

}  // namespace nitro_onnx::core::detail

namespace nitro_onnx::core {

Environment& Environment::shared() {
  detail::envHandle();
  static Environment instance;
  return instance;
}

}  // namespace nitro_onnx::core
