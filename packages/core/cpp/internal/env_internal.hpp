#pragma once

#include "onnxruntime_c_api.h"

namespace nitro_onnx::core::detail {

// Process-wide environment; created once and intentionally never destroyed.
OrtEnv* envHandle();

}  // namespace nitro_onnx::core::detail
