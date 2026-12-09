#pragma once

#include <stdexcept>
#include <string>

#include "nitro_onnx/vision/export.hpp"

namespace nitro_onnx::vision {

// Vision owns its error type instead of borrowing core::Error: the failure
// modes here (decode, unsupported pixel format) have no counterpart in the
// inference layer, and the integration layer maps these codes to JS once.
class NITRO_ONNX_VISION_API Error : public std::runtime_error {
public:
  enum class Code {
    InvalidArgument,      // caller passed an inconsistent buffer, view or option
    UnsupportedFormat,    // pixel format or container we do not handle in P1
    UnsupportedOperation, // valid request outside the P1 contract (Area upscale)
    DecodeFailed,         // container parsed but pixel data could not be produced
    OutOfMemory,          // allocation size overflow or actual allocation failure
    Internal,             // invariant broken; a bug in vision
    // A stage gave up instead of producing a result: the stage function did not
    // answer within its deadline, or stop()/release() withdrew the frame first.
    // Both differ from Internal in that the caller caused them and can retry.
    Timeout,
    Cancelled,
  };

  Error(Code code, const std::string& message);

  Code code() const noexcept;

private:
  Code code_;
};

NITRO_ONNX_VISION_API const char* toString(Error::Code code) noexcept;

}  // namespace nitro_onnx::vision
