#pragma once

#include <optional>
#include <string>

#include "onnxruntime_c_api.h"

#include "nitro_onnx/core/error.hpp"

namespace nitro_onnx::core::detail {

// OrtApi is resolved once; every TU goes through this instead of OrtGetApiBase.
const OrtApi& api();

// Converts a failed OrtStatus into core::Error and always releases it.
inline void throwStatus(OrtStatus* status, Error::Code code, const std::string& context,
                        std::optional<std::string> provider = std::nullopt) {
  if (status == nullptr) {
    return;
  }
  const char* rawMessage = api().GetErrorMessage(status);
  const int ortErrorCode = static_cast<int>(api().GetErrorCode(status));
  api().ReleaseStatus(status);
  throw Error(code, context + ": " + (rawMessage != nullptr ? rawMessage : "unknown error"),
              std::move(provider), ortErrorCode);
}

}  // namespace nitro_onnx::core::detail
