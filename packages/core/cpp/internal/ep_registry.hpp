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

// Normalizes a provider name to the canonical known-EP name. Throws
// InvalidArgument for an unrecognized EP; this is the session-admission path.
std::string canonicalProviderName(const std::string& name);

// Non-throwing variant: returns the canonical name, or an empty string when the
// EP is unrecognized. For diagnostic parsing where an unknown provider must be
// counted as unattributed rather than aborting the readback.
std::string canonicalProviderNameOrEmpty(const std::string& name);

// QNN rejects both `backend_type` and `backend_path` in one session. Validates
// a single QNN preference's options up front and throws InvalidArgument on a
// conflict, before availability probing. Other providers are not inspected.
void validateQnnOptions(const EpPreference& preference);

// Strict mode (session.disable_cpu_ep_fallback=1) conflicts with an explicit
// CPU EP: ORT throws "Conflicting session configuration". Throws InvalidArgument
// when both are present; otherwise returns. Pure configuration check.
void validateStrictCpuConflict(const SessionOptions& options);

struct ProviderProbe {
  // A. Build capability: compiled into the runtime binary.
  bool compiled = false;
  // B. Factory registered: the compiled runtime exposes an append entry for
  // this EP. Evidence strength varies by EP: NNAPI resolves its append symbol,
  // XNNPACK's real append proves registration, but CoreML/QNN mirror `compiled`
  // (the GetAvailableProviders list) and do not probe the factory entry
  // independently. These are staged availability signals, not per-EP
  // independently verified registration results.
  bool factoryRegistered = false;
  // C. Device/library/platform present: required vendor libraries load and the
  // platform matches (QNN also checks the HTP skeleton dir). No device is
  // enumerated; this is an environment fact, not a registration or init result.
  bool devicePresent = false;
  // D. Append-ready: accepted by a throwaway SessionOptions. XNNPACK runs a real
  // append here; the other EPs infer readiness from B and C.
  bool appendReady = false;
  // Derived overall readiness: B && C && D. Kept for the listProviders / append
  // contract; the staged fields above distinguish why readiness is false.
  bool available = false;
  // Probe-level state. The standalone probe resolves only Ready or
  // RegistrationFailed; Registered / InitializationFailed are left for the real
  // session-creation path (see evidence.hpp). Not a per-node execution report.
  EpRuntimeState runtimeState = EpRuntimeState::RegistrationFailed;
  std::string reason;
  std::string vendor;
  std::string device;
};

// Availability plus the device ONNX Runtime reports for it, if any. `options`
// mirror the session EP options (e.g. a QNN `backend_path`); the probe reflects
// the configuration that would actually be appended, not vendor discovery alone.
ProviderProbe probeProvider(const std::string& canonicalName,
                            const std::vector<ProviderOption>& options = {});

}  // namespace nitro_onnx::core::detail
