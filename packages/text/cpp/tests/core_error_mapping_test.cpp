// Core error taxonomy -> text wire codes (P3 #47): the load path must not fold
// every core failure into MODEL_LOAD_FAILED, and the run path must keep the
// actionable codes (memory, cancellation) instead of collapsing to
// INFERENCE_FAILED. The mapping lives in model/CoreErrorMapping.hpp; this test
// pins every core enum to its text code on both stages.

#include <cstdio>
#include <string>

#include "model/CoreErrorMapping.hpp"
#include "TextErrors.hpp"

using namespace nitro::onnx::text;
namespace core = ::nitro_onnx::core;
using core::Error;
using core::NativeError;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_failures;
  }
}

void expect(Error::Code core, ErrorStage stage, TextErrorCode expected, const std::string& what) {
  const TextErrorCode actual = textCodeForCoreError(core, stage);
  check(actual == expected, what + " -> " + textErrorCodeName(actual));
}

}  // namespace

int main() {
  // Load: a bad EP name / option handed to load() is CONFIG_INVALID; a missing
  // or failing EP reports FEATURE_UNAVAILABLE; ORT load/creation stays
  // MODEL_LOAD_FAILED; memory and cancellation keep their own actionable codes.
  expect(Error::Code::InvalidArgument, ErrorStage::Load, TextErrorCode::ConfigInvalid,
         "load InvalidArgument");
  expect(Error::Code::UnsupportedType, ErrorStage::Load, TextErrorCode::ModelContractMismatch,
         "load UnsupportedType");
  expect(Error::Code::ProviderUnavailable, ErrorStage::Load, TextErrorCode::FeatureUnavailable,
         "load ProviderUnavailable");
  expect(Error::Code::ProviderInitializationFailed, ErrorStage::Load,
         TextErrorCode::FeatureUnavailable, "load ProviderInitializationFailed");
  expect(Error::Code::ModelLoadFailed, ErrorStage::Load, TextErrorCode::ModelLoadFailed,
         "load ModelLoadFailed");
  expect(Error::Code::SessionCreationFailed, ErrorStage::Load, TextErrorCode::ModelLoadFailed,
         "load SessionCreationFailed");
  expect(Error::Code::InferenceFailed, ErrorStage::Load, TextErrorCode::ModelLoadFailed,
         "load InferenceFailed");
  expect(Error::Code::OutOfMemory, ErrorStage::Load, TextErrorCode::MemoryLimitExceeded,
         "load OutOfMemory");
  expect(Error::Code::InternalError, ErrorStage::Load, TextErrorCode::ModelLoadFailed,
         "load InternalError");
  expect(Error::Code::Timeout, ErrorStage::Load, TextErrorCode::ModelLoadFailed, "load Timeout");
  expect(Error::Code::Cancelled, ErrorStage::Load, TextErrorCode::RequestCancelled,
         "load Cancelled");

  // Run: a session is already up, so argument/provider hiccups surface as
  // INFERENCE_FAILED (the text layer validated its own inputs; INVALID_INPUT
  // is not minted off the registered interface list). Memory and cancellation
  // still keep their own codes.
  expect(Error::Code::InvalidArgument, ErrorStage::Run, TextErrorCode::InferenceFailed,
         "run InvalidArgument");
  expect(Error::Code::UnsupportedType, ErrorStage::Run, TextErrorCode::ModelContractMismatch,
         "run UnsupportedType");
  expect(Error::Code::ProviderUnavailable, ErrorStage::Run, TextErrorCode::InferenceFailed,
         "run ProviderUnavailable");
  expect(Error::Code::ProviderInitializationFailed, ErrorStage::Run, TextErrorCode::InferenceFailed,
         "run ProviderInitializationFailed");
  expect(Error::Code::ModelLoadFailed, ErrorStage::Run, TextErrorCode::InferenceFailed,
         "run ModelLoadFailed");
  expect(Error::Code::SessionCreationFailed, ErrorStage::Run, TextErrorCode::InferenceFailed,
         "run SessionCreationFailed");
  expect(Error::Code::InferenceFailed, ErrorStage::Run, TextErrorCode::InferenceFailed,
         "run InferenceFailed");
  expect(Error::Code::OutOfMemory, ErrorStage::Run, TextErrorCode::MemoryLimitExceeded,
         "run OutOfMemory");
  expect(Error::Code::InternalError, ErrorStage::Run, TextErrorCode::InferenceFailed,
         "run InternalError");
  expect(Error::Code::Timeout, ErrorStage::Run, TextErrorCode::InferenceFailed, "run Timeout");
  expect(Error::Code::Cancelled, ErrorStage::Run, TextErrorCode::RequestCancelled,
         "run Cancelled");

  // The run helper must prefix the mapped wire code and keep the core message.
  try {
    throwCoreRunError(NativeError{Error::Code::OutOfMemory, "alloc 2048 MB"});
    check(false, "throwCoreRunError rethrew");
  } catch (const TextException& e) {
    check(e.code() == TextErrorCode::MemoryLimitExceeded, "run OOM helper code");
    check(std::string(e.what()) == "MEMORY_LIMIT_EXCEEDED: alloc 2048 MB",
          "run OOM helper message prefix");
  }
  try {
    throwCoreRunError(NativeError{Error::Code::Cancelled, "stopped before run"});
    check(false, "cancellation rethrew");
  } catch (const TextException& e) {
    check(e.code() == TextErrorCode::RequestCancelled, "run cancel helper code");
  }

  if (g_failures == 0) {
    std::printf("core_error_mapping_test: ok\n");
    return 0;
  }
  std::fprintf(stderr, "core_error_mapping_test: %d failure(s)\n", g_failures);
  return 1;
}
