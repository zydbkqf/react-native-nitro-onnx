#pragma once

#include <stdexcept>
#include <string>

namespace nitro::onnx::text {

// Wire codes from P0-design §8.10. The spelling here is the one that travels in
// the exception message: Nitro turns a C++ exception into a JS Error that keeps
// only `message`, so `what()` is "CODE: detail" and the JS wrapper splits it
// back into `TextError.code`. Changing a name here is a breaking API change.
enum class TextErrorCode {
  InvalidUnicodeInput,
  EmptyText,
  InvalidInput,
  NotLoaded,
  AlreadyLoaded,
  LoadInProgress,
  RunInProgress,
  UnloadInFlight,
  ConfigInvalid,
  ModelLoadFailed,
  ModelContractMismatch,
  InputTooLong,
  BatchTooLarge,
  PrefixBoundaryUnresolved,
  PrefixUnsupported,
  TokenizerOffsetUnavailable,
  /** §3.5: the prebuilt tokenizer archive is not the ABI this header expects. */
  TokenizerAbiMismatch,
  UnsupportedTask,
  FeatureUnavailable,
  InferenceFailed,
};

inline const char* textErrorCodeName(TextErrorCode code) {
  switch (code) {
    case TextErrorCode::InvalidUnicodeInput: return "INVALID_UNICODE_INPUT";
    case TextErrorCode::EmptyText: return "EMPTY_TEXT";
    case TextErrorCode::InvalidInput: return "INVALID_INPUT";
    case TextErrorCode::NotLoaded: return "NOT_LOADED";
    case TextErrorCode::AlreadyLoaded: return "ALREADY_LOADED";
    case TextErrorCode::LoadInProgress: return "LOAD_IN_PROGRESS";
    case TextErrorCode::RunInProgress: return "RUN_IN_PROGRESS";
    case TextErrorCode::UnloadInFlight: return "UNLOAD_IN_FLIGHT";
    case TextErrorCode::ConfigInvalid: return "CONFIG_INVALID";
    case TextErrorCode::ModelLoadFailed: return "MODEL_LOAD_FAILED";
    case TextErrorCode::ModelContractMismatch: return "MODEL_CONTRACT_MISMATCH";
    case TextErrorCode::InputTooLong: return "INPUT_TOO_LONG";
    case TextErrorCode::BatchTooLarge: return "BATCH_TOO_LARGE";
    case TextErrorCode::PrefixBoundaryUnresolved: return "PREFIX_BOUNDARY_UNRESOLVED";
    case TextErrorCode::PrefixUnsupported: return "PREFIX_UNSUPPORTED";
    case TextErrorCode::TokenizerOffsetUnavailable: return "TOKENIZER_OFFSET_UNAVAILABLE";
    case TextErrorCode::TokenizerAbiMismatch: return "TOKENIZER_ABI_MISMATCH";
    case TextErrorCode::UnsupportedTask: return "UNSUPPORTED_TASK";
    case TextErrorCode::FeatureUnavailable: return "FEATURE_UNAVAILABLE";
    case TextErrorCode::InferenceFailed: return "INFERENCE_FAILED";
  }
  return "INTERNAL";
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
