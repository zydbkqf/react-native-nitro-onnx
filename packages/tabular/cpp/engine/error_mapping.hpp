#pragma once

#include "TabularErrors.hpp"
#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/core/native_result.hpp"

namespace nitro::onnx::tabular::engine {

namespace core = ::nitro_onnx::core;

// Where a core failure surfaced. A bad EP name / option is a CONFIG_INVALID at
// load; an argument invariant that reaches a loaded session is a runtime
// failure once the session is up (design §12.1).
enum class ErrorStage { Load, Run };

// Maps the core error taxonomy onto the tabular wire codes (§9.4). The core
// message stays in `detail` so the failing node / provider name is not lost.
//
// Stage matters: a bad EP name / option is a CONFIG_INVALID at load; once the
// session is up, a provider or runtime failure that surfaces during inference
// is MODEL_RUN_FAILED, not a contract mismatch. UnsupportedType stays a
// contract problem in both stages: it means the schema/metadata dtype or shape
// does not line up with the loaded model.
inline TabularErrorCode tabularCodeForCoreError(core::Error::Code code, ErrorStage stage) noexcept {
  switch (code) {
    case core::Error::Code::InvalidArgument:
      return stage == ErrorStage::Load ? TabularErrorCode::ConfigInvalid
                                       : TabularErrorCode::ModelRunFailed;
    case core::Error::Code::UnsupportedType:
      return TabularErrorCode::ModelContractMismatch;
    case core::Error::Code::ProviderUnavailable:
    case core::Error::Code::ProviderInitializationFailed:
      return stage == ErrorStage::Load ? TabularErrorCode::ConfigInvalid
                                       : TabularErrorCode::ModelRunFailed;
    case core::Error::Code::ModelLoadFailed:
    case core::Error::Code::SessionCreationFailed:
      return stage == ErrorStage::Load ? TabularErrorCode::ModelLoadFailed
                                       : TabularErrorCode::ModelRunFailed;
    case core::Error::Code::InferenceFailed:
    case core::Error::Code::InternalError:
    case core::Error::Code::Timeout:
    case core::Error::Code::Cancelled:
    case core::Error::Code::OutOfMemory:
      return TabularErrorCode::ModelRunFailed;
  }
  return stage == ErrorStage::Load ? TabularErrorCode::ModelLoadFailed
                                   : TabularErrorCode::ModelRunFailed;
}

}  // namespace nitro::onnx::tabular::engine
