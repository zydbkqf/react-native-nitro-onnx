#pragma once

#include <optional>
#include <string>

#include "onnxruntime_c_api.h"

#include "nitro_onnx/core/error.hpp"

namespace nitro_onnx::core::detail {

// OrtApi is resolved once; every TU goes through this instead of OrtGetApiBase.
const OrtApi& api();

// Owns an OrtStatus and releases it on scope exit. Every failure path calls a
// throwing operation (string growth, Error construction), so a bare
// ReleaseStatus-then-return would leak on bad_alloc.
class StatusOwner {
 public:
  explicit StatusOwner(OrtStatus* status) noexcept : status_(status) {}
  ~StatusOwner() {
    if (status_ != nullptr) {
      api().ReleaseStatus(status_);
    }
  }
  StatusOwner(const StatusOwner&) = delete;
  StatusOwner& operator=(const StatusOwner&) = delete;

 private:
  OrtStatus* status_ = nullptr;
};

// Converts a failed OrtStatus into core::Error and always releases it.
inline void throwStatus(OrtStatus* status, Error::Code code, const std::string& context,
                        std::optional<std::string> provider = std::nullopt) {
  if (status == nullptr) {
    return;
  }
  const int ortErrorCode = static_cast<int>(api().GetErrorCode(status));
  std::string message;
  {
    // The message buffer belongs to the status, so it is copied while the
    // status is still owned.
    const StatusOwner owner(status);
    const char* rawMessage = api().GetErrorMessage(status);
    message = rawMessage != nullptr ? rawMessage : "unknown error";
  }
  throw Error(code, context + ": " + message, std::move(provider), ortErrorCode);
}

}  // namespace nitro_onnx::core::detail
