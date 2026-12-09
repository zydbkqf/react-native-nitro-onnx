#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {

Error::Error(Code code, const std::string& message)
    : std::runtime_error(message), code_(code) {}

Error::Code Error::code() const noexcept { return code_; }

const char* toString(Error::Code code) noexcept {
  switch (code) {
    case Error::Code::InvalidArgument:
      return "InvalidArgument";
    case Error::Code::UnsupportedFormat:
      return "UnsupportedFormat";
    case Error::Code::UnsupportedOperation:
      return "UnsupportedOperation";
    case Error::Code::DecodeFailed:
      return "DecodeFailed";
    case Error::Code::OutOfMemory:
      return "OutOfMemory";
    case Error::Code::Internal:
      return "Internal";
    case Error::Code::Timeout:
      return "Timeout";
    case Error::Code::Cancelled:
      return "Cancelled";
  }
  return "Unknown";
}

}  // namespace nitro_onnx::vision
