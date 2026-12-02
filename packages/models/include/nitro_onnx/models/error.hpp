#pragma once

#include <stdexcept>
#include <string>

#include "nitro_onnx/models/export.hpp"

namespace nitro_onnx::models {

// Models owns its error type for the same reason Vision does: the failure modes
// here are about model outputs (a layout nobody expected, a class id outside the
// label table), not about pixels or sessions. Integration maps these codes to
// the JavaScript face once, in one place.
class NITRO_ONNX_MODELS_API Error : public std::runtime_error {
public:
  enum class Code {
    InvalidArgument,   // caller passed a view or option the decoder cannot use
    UnsupportedOutput, // valid tensor, layout or dtype this decoder does not handle
    Internal,          // invariant broken; a bug in models
  };

  Error(Code code, const std::string& message);

  Code code() const noexcept;

private:
  Code code_;
};

const char* toString(Error::Code code) noexcept;

}  // namespace nitro_onnx::models
