#pragma once

#include <string>
#include <vector>

#include "onnxruntime_c_api.h"

#include "nitro_onnx/core/ep.hpp"
#include "nitro_onnx/core/session_options.hpp"
#include "internal/evidence.hpp"

namespace nitro_onnx::core::detail {

// Appends the configured providers in preference order and guarantees a CPU
// fallback. Throws ProviderUnavailable / ProviderInitializationFailed only for
// preferences marked required. Optional preferences named in `skipped` are
// left out, which is how session creation retries without a failing provider.
void appendExecutionProviders(const SessionOptions& options, OrtSessionOptions* ortOptions,
                              const std::vector<std::string>& skipped);

// Providers ONNX Runtime attributes to the session's inputs and outputs.
std::vector<std::string> queryActiveProviders(const OrtSession* session, size_t inputCount,
                                              size_t outputCount);

std::string canonicalProviderName(const std::string& name);

// QNN rejects both `backend_type` and `backend_path` in one session. Validates
// a single QNN preference's options up front and throws InvalidArgument on a
// conflict, before availability probing. Other providers are not inspected.
void validateQnnOptions(const EpPreference& preference);

// Strict mode (session.disable_cpu_ep_fallback=1) conflicts with an explicit
// CPU EP: ORT throws "Conflicting session configuration". Throws InvalidArgument
// when both are present; otherwise returns. Pure configuration check.
void validateStrictCpuConflict(const SessionOptions& options);

struct ProviderProbe {
  // Compiled into the runtime binary (build capability, dimension A).
  bool compiled = false;
  // Available on this device right now (runtime state, dimension B). Distinct
  // from compiled: a provider can be compiled in but unavailable on this device.
  bool available = false;
  // Registration/init state for this device. The C API exposes only free-form
  // failure text, so this is the staged probe result, not a per-node report.
  EpRuntimeState runtimeState = EpRuntimeState::RegistrationFailed;
  std::string reason;
  std::string vendor;
  std::string device;
};

// Availability plus the device ONNX Runtime reports for it, if any.
ProviderProbe probeProvider(const std::string& canonicalName);

}  // namespace nitro_onnx::core::detail
