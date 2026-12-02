#include "internal/api.hpp"

namespace nitro_onnx::core::detail {

const OrtApi& api() {
  static const OrtApi* instance = [] {
    const OrtApiBase* base = OrtGetApiBase();
    const OrtApi* resolved = base != nullptr ? base->GetApi(ORT_API_VERSION) : nullptr;
    if (resolved == nullptr) {
      throw Error(Error::Code::InternalError,
                  "ONNX Runtime 1.28 C API is not available in this build");
    }
    return resolved;
  }();
  return *instance;
}

}  // namespace nitro_onnx::core::detail
