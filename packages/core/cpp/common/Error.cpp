#include "nitro_onnx/core/error.hpp"

#include <utility>

namespace nitro_onnx::core {

Error::Error(Code code, const std::string& message, std::optional<std::string> provider,
             int ortErrorCode)
    : std::runtime_error(message),
      code_(code),
      provider_(std::move(provider)),
      ortErrorCode_(ortErrorCode) {}

Error::Code Error::code() const noexcept { return code_; }

const std::optional<std::string>& Error::provider() const noexcept { return provider_; }

int Error::ortErrorCode() const noexcept { return ortErrorCode_; }

const char* toString(Error::Code code) noexcept {
  switch (code) {
    case Error::Code::InvalidArgument:
      return "InvalidArgument";
    case Error::Code::UnsupportedType:
      return "UnsupportedType";
    case Error::Code::ProviderUnavailable:
      return "ProviderUnavailable";
    case Error::Code::ProviderInitializationFailed:
      return "ProviderInitializationFailed";
    case Error::Code::ModelLoadFailed:
      return "ModelLoadFailed";
    case Error::Code::SessionCreationFailed:
      return "SessionCreationFailed";
    case Error::Code::InferenceFailed:
      return "InferenceFailed";
    case Error::Code::OutOfMemory:
      return "OutOfMemory";
    case Error::Code::InternalError:
      return "InternalError";
    case Error::Code::Timeout:
      return "Timeout";
    case Error::Code::Cancelled:
      return "Cancelled";
  }
  return "Unknown";
}

}  // namespace nitro_onnx::core
