#pragma once

#include <string>

#include "TextErrors.hpp"
#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/core/native_result.hpp"

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;

// Where a core failure surfaced. The same core code maps differently on the two
// paths: a bad EP name / option is a CONFIG_INVALID handed to `load()`, but an
// argument invariant that slips through to a loaded session surfaces as an
// INFERENCE_FAILED (the text layer already validated its own inputs, and
// §8.10.1 forbids minting INVALID_INPUT off the registered interface list).
enum class ErrorStage { Load, Run };

// Maps a core error taxonomy onto the text wire codes (P0-design §8.10 /
// §8.10.1). Core codes the text contract has no direct counterpart for fall to
// the closest failure class; the core message stays in `detail` so the failing
// node / provider name is not lost.
inline TextErrorCode textCodeForCoreError(core::Error::Code code, ErrorStage stage) noexcept {
  switch (code) {
    case core::Error::Code::InvalidArgument:
      return stage == ErrorStage::Load ? TextErrorCode::ConfigInvalid
                                       : TextErrorCode::InferenceFailed;
    case core::Error::Code::UnsupportedType:
      // The graph's dtype is not what this build/model contract accepts.
      return TextErrorCode::ModelContractMismatch;
    case core::Error::Code::ProviderUnavailable:
    case core::Error::Code::ProviderInitializationFailed:
      // At load the EP is missing from this build/runtime, which is the
      // FEATURE_UNAVAILABLE case (§8.10); once a session is up again it is a
      // runtime failure, not a missing component.
      return stage == ErrorStage::Load ? TextErrorCode::FeatureUnavailable
                                       : TextErrorCode::InferenceFailed;
    case core::Error::Code::ModelLoadFailed:
    case core::Error::Code::SessionCreationFailed:
      return stage == ErrorStage::Load ? TextErrorCode::ModelLoadFailed
                                       : TextErrorCode::InferenceFailed;
    case core::Error::Code::InferenceFailed:
      return stage == ErrorStage::Load ? TextErrorCode::ModelLoadFailed
                                       : TextErrorCode::InferenceFailed;
    case core::Error::Code::OutOfMemory:
      return TextErrorCode::MemoryLimitExceeded;
    case core::Error::Code::InternalError:
      return stage == ErrorStage::Load ? TextErrorCode::ModelLoadFailed
                                       : TextErrorCode::InferenceFailed;
    case core::Error::Code::Timeout:
      return stage == ErrorStage::Load ? TextErrorCode::ModelLoadFailed
                                       : TextErrorCode::InferenceFailed;
    case core::Error::Code::Cancelled:
      return TextErrorCode::RequestCancelled;
  }
  return stage == ErrorStage::Load ? TextErrorCode::ModelLoadFailed
                                   : TextErrorCode::InferenceFailed;
}

// Throws the mapped TextException. The core message is the detail, prefixed
// with the wire code by TextException itself.
[[noreturn]] inline void throwCoreError(const core::Error& error, ErrorStage stage) {
  throw TextException(textCodeForCoreError(error.code(), stage), error.what());
}

// Run-side variant for a NativeError carried across the package boundary.
[[noreturn]] inline void throwCoreRunError(const core::NativeError& error) {
  throw TextException(textCodeForCoreError(error.code, ErrorStage::Run), error.message);
}

}  // namespace nitro::onnx::text
