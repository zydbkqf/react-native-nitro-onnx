#pragma once

#include <optional>
#include <stdexcept>
#include <string>

#include "nitro_onnx/core/export.hpp"

namespace nitro_onnx::core {

// Every failure leaves the core as this type. Callers never see OrtStatus.
class NITRO_ONNX_CORE_API Error : public std::runtime_error {
public:
  enum class Code {
    InvalidArgument,
    UnsupportedType,
    ProviderUnavailable,
    ProviderInitializationFailed,
    ModelLoadFailed,
    SessionCreationFailed,
    InferenceFailed,
    // Allocation failures get their own code because a caller can act on it
    // (drop a scratch buffer, retry at a smaller extent) while InternalError
    // means "file a bug".
    OutOfMemory,
    InternalError,
    // A stage stopped waiting for its work. `Timeout` is the function never
    // answering in time; `Cancelled` is stop()/release() withdrawing the frame.
    Timeout,
    Cancelled,
  };

  Error(Code code, const std::string& message,
        std::optional<std::string> provider = std::nullopt,
        int ortErrorCode = 0);

  Code code() const noexcept;
  const std::optional<std::string>& provider() const noexcept;
  int ortErrorCode() const noexcept;

private:
  Code code_;
  std::optional<std::string> provider_;
  int ortErrorCode_;
};

NITRO_ONNX_CORE_API const char* toString(Error::Code code) noexcept;

}  // namespace nitro_onnx::core
