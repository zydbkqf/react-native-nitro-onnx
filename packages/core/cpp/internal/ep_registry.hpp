#pragma once

#include <string>
#include <vector>

#include "onnxruntime_c_api.h"

#include "nitro_onnx/core/ep.hpp"
#include "nitro_onnx/core/session_options.hpp"

namespace nitro_onnx::core::detail {

// Appends the configured providers in preference order and guarantees a CPU
// fallback. Throws ProviderUnavailable / ProviderInitializationFailed only for
// preferences marked required. With includeOptional == false the optional
// preferences are skipped, which is how session creation retries without them.
void appendExecutionProviders(const SessionOptions& options, OrtSessionOptions* ortOptions,
                              bool includeOptional);

// Providers ONNX Runtime attributes to the session's inputs and outputs.
std::vector<std::string> queryActiveProviders(const OrtSession* session, size_t inputCount,
                                              size_t outputCount);

std::string canonicalProviderName(const std::string& name);

struct ProviderProbe {
  bool available = false;
  std::string reason;
  std::string vendor;
  std::string device;
};

// Availability plus the device ONNX Runtime reports for it, if any.
ProviderProbe probeProvider(const std::string& canonicalName);

}  // namespace nitro_onnx::core::detail
