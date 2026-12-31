#pragma once

#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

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

// Which input segment a rejected row came from (§9.4 envelope context).
enum class RowSource { Rows, History, Future };

// Structured per-row context carried alongside a batch-validation rejection.
// Empty fields are omitted from the envelope; the human-readable detail stays in
// the exception's detail string. `rowIndex` is the original rows index (not the
// merged history+rows internal index) and is unset for a history segment row.
struct ErrorContext {
  std::optional<std::size_t> rowIndex;
  std::string feature;
  std::optional<RowSource> source;
};

inline const char* rowSourceName(RowSource source) noexcept {
  switch (source) {
    case RowSource::Rows:
      return "rows";
    case RowSource::History:
      return "history";
    case RowSource::Future:
      return "future";
  }
  return "rows";
}

// Codes carried by the BATCH_VALIDATION_FAILED envelope (design §9.4, scheme B).
// Input-parsing and feature-computation rejects on this list are re-packaged at
// the predict boundary; load-time, run-time and output-validation codes are not.
inline bool isBatchValidationCause(TabularErrorCode code) {
  switch (code) {
    case TabularErrorCode::FeatureInvalid:
    case TabularErrorCode::SchemaTypeMismatch:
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

// Packs a cause and its structured context into the envelope detail:
// `cause=<CAUSE> [rowIndex=<n>] [feature=<name>] [source=<rows|history>]; <detail>`.
// The `BATCH_VALIDATION_FAILED:` top-level prefix is added by the exception
// constructor.
inline std::string batchValidationEnvelope(TabularErrorCode cause, const ErrorContext& context,
                                           const std::string& detail) {
  std::string out = std::string("cause=") + tabularErrorCodeName(cause);
  if (context.rowIndex.has_value()) {
    out += " rowIndex=" + std::to_string(*context.rowIndex);
  }
  if (!context.feature.empty()) {
    out += " feature=" + context.feature;
  }
  if (context.source.has_value()) {
    out += " source=";
    out += rowSourceName(*context.source);
  }
  out += "; " + detail;
  return out;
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
  explicit TabularException(TabularErrorCode code, const std::string& detail,
                            ErrorContext context = {})
      : std::runtime_error(std::string(tabularErrorCodeName(code)) + ": " + detail),
        code_(code), detail_(detail), context_(std::move(context)) {}

  TabularErrorCode code() const { return code_; }

  const std::string& detail() const { return detail_; }

  const ErrorContext& context() const { return context_; }

 private:
  TabularErrorCode code_;
  std::string detail_;
  ErrorContext context_;
};

}  // namespace nitro::onnx::tabular
