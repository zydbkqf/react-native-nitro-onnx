#pragma once

#include <iterator>
#include <stdexcept>
#include <string>

namespace nitro::onnx::text {

// Wire codes from P0-design §8.10 plus the P2 asset/lease layer. The spelling
// travels in the exception message: Nitro turns a C++ exception into a JS Error
// that keeps only `message`, so `what()` is "CODE: detail" and the JS wrapper
// splits it back into `TextError.code`. Changing a wire name is a breaking API
// change.
//
// The list itself lives in TextErrors.def so the enum and the name table cannot
// disagree; neither is edited here.
enum class TextErrorCode {
#define NITRO_TEXT_ERROR_CODE(enum_name, wire_name) enum_name,
#include "TextErrors.def"
#undef NITRO_TEXT_ERROR_CODE
};

/** Wire names in declaration order, i.e. indexed by the enum value. */
inline constexpr const char* kTextErrorCodeNames[] = {
#define NITRO_TEXT_ERROR_CODE(enum_name, wire_name) wire_name,
#include "TextErrors.def"
#undef NITRO_TEXT_ERROR_CODE
};

inline constexpr size_t kTextErrorCodeCount = std::size(kTextErrorCodeNames);

inline const char* textErrorCodeName(TextErrorCode code) {
  const auto index = static_cast<size_t>(code);
  return index < kTextErrorCodeCount ? kTextErrorCodeNames[index] : "INTERNAL";
}

// Thrown by the native layer and caught by the JS wrapper. `detail` stays
// human-readable because it ends up in the JS Error message after the prefix.
class TextException final : public std::runtime_error {
 public:
  explicit TextException(TextErrorCode code, const std::string& detail)
      : std::runtime_error(std::string(textErrorCodeName(code)) + ": " + detail), code_(code) {}

  TextErrorCode code() const { return code_; }

 private:
  TextErrorCode code_;
};

}  // namespace nitro::onnx::text