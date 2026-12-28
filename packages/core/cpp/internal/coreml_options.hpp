#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "nitro_onnx/core/ep.hpp"

namespace nitro_onnx::core::detail {

// COREML_FLAG_CREATE_MLPROGRAM bit (coreml_provider_factory.h 0x010).
constexpr std::uint32_t kCoremlFlagCreateMlProgram = 0x010;

// Result of translating CoreML legacy factory options to the flags integer.
struct CoremlLegacyFlags {
  std::uint32_t flags = 0;
  // False when the options contain a key or value the legacy factory rejects.
  bool ok = false;
  // The offending entry when `ok` is false: "key=value" for a bad ModelFormat
  // value, the bare key for an unsupported option.
  std::string unsupported;
};

// Translates the CoreML options the legacy iOS factory accepts onto its flags
// integer. Platform and ORT independent so the translation can be unit tested
// off-device. Only ModelFormat is translated; any other key, and any
// unrecognized ModelFormat value, is rejected rather than dropped.
CoremlLegacyFlags coremlLegacyFlags(const std::vector<ProviderOption>& options);

}  // namespace nitro_onnx::core::detail
