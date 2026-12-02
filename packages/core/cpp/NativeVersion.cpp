#include "nitro_onnx/core/native_api_version.hpp"

#if !defined(NITRO_ONNX_NATIVE_API_VERSION)
#error "NITRO_ONNX_NATIVE_API_VERSION is not defined; core's CMake reads it from package.json"
#endif

namespace nitro_onnx::core {

const char* nativeApiVersion() noexcept { return NITRO_ONNX_NATIVE_API_VERSION; }

}  // namespace nitro_onnx::core
