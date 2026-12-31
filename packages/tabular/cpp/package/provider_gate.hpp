// §16.4.12 admission gate: XNNPACK resolves a symbolic batch extent to 1 when it
// builds its subgraph, so a dynamic-batch model yields one row whatever the input
// batch (Android 1.28 trace: fused Gemm `[8,8] -> [1,1]`). The decision below is a
// pure function of the probe result so the host contract test can drive every
// branch without a device: the interesting case is "requested, but this device
// does not enable it", which must stay allowed and run on CPU.

#pragma once

#include <cctype>
#include <string>

#include "nitro_onnx/core/ep.hpp"

namespace nitro::onnx::tabular::package {

// Identity is matched on canonical provider names only — the ORT name
// `XNNPACKExecutionProvider` or the short form `xnnpack`, case-insensitive — so a
// string that merely contains "xnnpack" is not treated as this EP. The cast to
// unsigned char keeps `std::tolower` well defined for bytes >= 0x80.
inline bool isXnnpackProviderName(const std::string& name) {
  static const std::string kShort = "xnnpack";
  static const std::string kOrt = "xnnpackexecutionprovider";
  if (name.size() != kShort.size() && name.size() != kOrt.size()) return false;
  std::string lowered;
  lowered.reserve(name.size());
  for (const char c : name) {
    lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  return lowered == kShort || lowered == kOrt;
}

// True only when the model is dynamic-batch *and* the device really enables
// XNNPACK. Core appends an unavailable EP as a no-op and falls back to CPU, so
// gating on the requested name alone would refuse a dynamic-batch model that would
// have run correctly on CPU.
inline bool refuseXnnpackDynamicBatch(bool dynamicBatch, const ::nitro_onnx::core::ProviderInfo& info) {
  return dynamicBatch && info.available && isXnnpackProviderName(info.name);
}

}  // namespace nitro::onnx::tabular::package
