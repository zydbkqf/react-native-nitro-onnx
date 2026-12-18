#pragma once

#include <string>
#include <vector>

#include "nitro_onnx/core/export.hpp"

namespace nitro_onnx::core {

// Provider options are forwarded verbatim to ONNX Runtime, e.g. QNN's
// "backend_path" or "htp_performance_mode". Keys are not interpreted by core.
struct ProviderOption {
  std::string key;
  std::string value;
};

// Name accepts either the ONNX Runtime name ("QNNExecutionProvider") or the
// short form ("qnn", "xnnpack", "coreml", "nnapi", "cpu"), case-insensitive.
//
// required only covers provider availability, provider initialization and
// rejection of provider options. It does not promise that the provider executes
// every node: ONNX Runtime may still place unsupported nodes on CPU.
struct EpPreference {
  std::string name;
  bool required = false;
  std::vector<ProviderOption> options;
};

struct ProviderInfo {
  // Canonical ONNX Runtime provider name, e.g. "CPUExecutionProvider".
  std::string name;
  std::string vendor;
  std::string device;
  // Available on this device right now, not merely compiled into the runtime.
  // A provider the binary did not compile in also reports available=false.
  // The separate build vs runtime split lives in the internal ProviderProbe;
  // P3 does not expose the compiled flag on this public struct (see §12).
  bool available = false;
  // Human-readable cause when available is false.
  std::string reason;
};

// Probes the runtime and the device. XNNPACK needs the provider compiled into
// the runtime and nothing else; QNN needs the runtime compiled in, the host
// libraries locatable and fastrpc present; NNAPI needs the provider compiled in
// and libneuralnetworks.so loadable.
NITRO_ONNX_CORE_API std::vector<ProviderInfo> listProviders();

// Probe a single provider by short name or ORT name. `options` mirror the
// session EP options (e.g. a QNN `backend_path`): the probe checks the caller's
// configured backend rather than relying on the runtime's vendor discovery, so
// a bundled QAIRT that vendor discovery would miss is reported correctly.
// Leave options empty for the system-level enumeration used by listProviders().
// On iOS the legacy CoreML factory accepts a flags integer only: a key/value
// CoreML option there is rejected up front, so the probe reports
// available=false with the unsupported keys in `reason`.
NITRO_ONNX_CORE_API ProviderInfo probeProvider(const std::string& name,
                                               const std::vector<ProviderOption>& options = {});

}  // namespace nitro_onnx::core
