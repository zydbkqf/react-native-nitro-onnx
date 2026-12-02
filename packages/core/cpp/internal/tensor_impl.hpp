#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "onnxruntime_c_api.h"

#include "nitro_onnx/core/tensor.hpp"

namespace nitro_onnx::core::detail {

struct TensorImpl {
  OrtValue* value = nullptr;
  DType dtype = DType::Float32;
  std::vector<int64_t> shape;
  size_t bytes = 0;
};

// Internal accessor: Session needs the OrtValue without exposing ORT types in
// the public header.
struct TensorAccess {
  static OrtValue* value(const Tensor& tensor) noexcept { return tensor.impl_->value; }
};

}  // namespace nitro_onnx::core::detail
