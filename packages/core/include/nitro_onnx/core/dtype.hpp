#pragma once

#include "nitro_onnx/core/export.hpp"
#include <cstddef>

namespace nitro_onnx::core {

// P0 covers the numeric and bool element types the vision models use.
// String, BFloat16, complex, sequence/map/optional and sparse tensors are
// reported as unsupported rather than half-parsed.
enum class DType {
  Float32,
  Float16,
  Float64,
  Int8,
  UInt8,
  Int16,
  UInt16,
  Int32,
  UInt32,
  Int64,
  Bool,
};

// Size of one element in bytes. Bool follows ONNX Runtime's layout: one byte
// per element, 0 means false and any non-zero value means true.
NITRO_ONNX_CORE_API size_t elementSize(DType dtype) noexcept;

NITRO_ONNX_CORE_API const char* toString(DType dtype) noexcept;

}  // namespace nitro_onnx::core
