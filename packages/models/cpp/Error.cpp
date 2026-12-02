#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::models {

Error::Error(Code code, const std::string& message) : std::runtime_error(message), code_(code) {}

Error::Code Error::code() const noexcept { return code_; }

const char* toString(Error::Code code) noexcept {
  switch (code) {
    case Error::Code::InvalidArgument:
      return "InvalidArgument";
    case Error::Code::UnsupportedOutput:
      return "UnsupportedOutput";
    case Error::Code::Internal:
      return "Internal";
  }
  return "Unknown";
}

}  // namespace nitro_onnx::models
