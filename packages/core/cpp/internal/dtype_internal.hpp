#pragma once

#include <optional>

#include "onnxruntime_c_api.h"

#include "nitro_onnx/core/dtype.hpp"

namespace nitro_onnx::core::detail {

std::optional<DType> dtypeFromOrt(ONNXTensorElementDataType type) noexcept;

ONNXTensorElementDataType dtypeToOrt(DType dtype);

// Human-readable ONNX type name for metadata that is not a tensor.
const char* onnxTypeName(ONNXType type) noexcept;

}  // namespace nitro_onnx::core::detail
