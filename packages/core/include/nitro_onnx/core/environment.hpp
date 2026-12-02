#pragma once

#include "nitro_onnx/core/export.hpp"

namespace nitro_onnx::core {

// Process-wide ONNX Runtime environment. Created lazily on first use and
// deliberately never destroyed: the environment has to outlive every session
// and value, and tearing it down during static destruction races with other
// global destructors.
//
// Only core touches the underlying OrtEnv. There is no log-severity setter
// because ONNX Runtime 1.28 cannot change an existing environment's level;
// use SessionOptions::logSeverity per session instead.
class NITRO_ONNX_CORE_API Environment {
public:
  // Creates the environment on first call.
  static Environment& shared();

private:
  Environment() = default;
};

}  // namespace nitro_onnx::core
