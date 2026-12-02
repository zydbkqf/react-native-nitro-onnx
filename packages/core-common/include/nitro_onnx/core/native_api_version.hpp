#pragma once

#include "nitro_onnx/core/export.hpp"

namespace nitro_onnx::core {

// The native API version travels with the npm package version: every release of
// @react-native-nitro-onnx/core is a native API release, so a package pair that
// disagrees here was not installed together.
//
// Defined in core's ORT-free half and resolved at link time rather than baked into
// every consumer's translation unit. A macro would have to be forwarded through
// CMake, podspec and Gradle before it reached a caller; a symbol just links.
NITRO_ONNX_CORE_API const char* nativeApiVersion() noexcept;

}  // namespace nitro_onnx::core
