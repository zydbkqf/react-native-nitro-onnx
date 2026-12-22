#pragma once

#include <iterator>
#include <stdexcept>
#include <string>

namespace nitro::onnx::tabular {

// Wire codes from design §9.4. The spelling travels in the exception message:
// Nitro turns a C++ exception into a JS Error that keeps only `message`, so
// `what()` is "CODE: detail" and the JS wrapper splits it back into
// `TabularError.code`. Changing a wire name is a breaking API change.
//
// The list itself lives in TabularErrors.def so the enum and the name table
// cannot disagree; neither is edited here.
enum class TabularErrorCode {
#define NITRO_TABULAR_ERROR_CODE(enum_name, wire_name) enum_name,
#include "TabularErrors.def"
#undef NITRO_TABULAR_ERROR_CODE
};

/** Wire names in declaration order, i.e. indexed by the enum value. */
inline constexpr const char* kTabularErrorCodeNames[] = {
#define NITRO_TABULAR_ERROR_CODE(enum_name, wire_name) wire_name,
#include "TabularErrors.def"
#undef NITRO_TABULAR_ERROR_CODE
};

inline constexpr size_t kTabularErrorCodeCount = std::size(kTabularErrorCodeNames);

inline const char* tabularErrorCodeName(TabularErrorCode code) {
  const auto index = static_cast<size_t>(code);
  return index < kTabularErrorCodeCount ? kTabularErrorCodeNames[index] : "INTERNAL";
}

// Thrown by the native layer and caught by the JS wrapper. `detail` stays
// human-readable because it ends up in the JS Error message after the prefix.
//
// The BATCH_VALIDATION_FAILED envelope packs its concrete failure into the
// message: `cause=<CAUSE> rowIndex=<n> feature=<name> source=<rows|history>;
// <detail>`. The JS side parses that shape into TabularError.cause / rowIndex /
// feature / source.
class TabularException final : public std::runtime_error {
 public:
  explicit TabularException(TabularErrorCode code, const std::string& detail)
      : std::runtime_error(std::string(tabularErrorCodeName(code)) + ": " + detail),
        code_(code) {}

  TabularErrorCode code() const { return code_; }

 private:
  TabularErrorCode code_;
};

}  // namespace nitro::onnx::tabular
