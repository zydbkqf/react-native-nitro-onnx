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

// Codes carried by the BATCH_VALIDATION_FAILED envelope (design §9.4, scheme B).
// Input-parsing and feature-computation rejects on this list are re-packaged at
// the predict boundary; load-time, run-time and output-validation codes are not.
inline bool isBatchValidationCause(TabularErrorCode code) {
  switch (code) {
    case TabularErrorCode::FeatureInvalid:
    case TabularErrorCode::SchemaTypeMismatch:
    case TabularErrorCode::SchemaColumnMissing:
    case TabularErrorCode::NonFiniteValue:
    case TabularErrorCode::MissingTimeColumn:
    case TabularErrorCode::InvalidTime:
    case TabularErrorCode::DuplicateRowKey:
    case TabularErrorCode::MatchMultipleCandidates:
      return true;
    default:
      return false;
  }
}

// Packs a cause into the envelope detail: `cause=<CAUSE>; <detail>`. The
// `BATCH_VALIDATION_FAILED:` top-level prefix is added by the exception
// constructor. Row/feature/source context a raising site recorded in `detail`
// stays there; the JS side parses whichever fields the regex can recover.
inline std::string batchValidationEnvelope(TabularErrorCode cause, const std::string& detail) {
  return std::string("cause=") + tabularErrorCodeName(cause) + "; " + detail;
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
        code_(code), detail_(detail) {}

  TabularErrorCode code() const { return code_; }

  const std::string& detail() const { return detail_; }

 private:
  TabularErrorCode code_;
  std::string detail_;
};

}  // namespace nitro::onnx::tabular
