#include "nitro_onnx/core/dtype.hpp"

#include "internal/dtype_internal.hpp"

namespace nitro_onnx::core {

namespace detail {

std::optional<DType> dtypeFromOrt(ONNXTensorElementDataType type) noexcept {
  switch (type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return DType::Float32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      return DType::Float16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
      return DType::Float64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      return DType::Int8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
      return DType::UInt8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
      return DType::Int16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
      return DType::UInt16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
      return DType::Int32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
      return DType::UInt32;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
      return DType::Int64;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
      return DType::Bool;
    default:
      return std::nullopt;
  }
}

ONNXTensorElementDataType dtypeToOrt(DType dtype) {
  switch (dtype) {
    case DType::Float32:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    case DType::Float16:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    case DType::Float64:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE;
    case DType::Int8:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8;
    case DType::UInt8:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8;
    case DType::Int16:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16;
    case DType::UInt16:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16;
    case DType::Int32:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32;
    case DType::UInt32:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32;
    case DType::Int64:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    case DType::Bool:
      return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
  }
  return ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
}

const char* onnxTypeName(ONNXType type) noexcept {
  switch (type) {
    case ONNX_TYPE_TENSOR:
      return "tensor";
    case ONNX_TYPE_SEQUENCE:
      return "sequence";
    case ONNX_TYPE_MAP:
      return "map";
    case ONNX_TYPE_OPAQUE:
      return "opaque";
    case ONNX_TYPE_SPARSETENSOR:
      return "sparsetensor";
    case ONNX_TYPE_OPTIONAL:
      return "optional";
    default:
      return "unknown";
  }
}

}  // namespace detail
}  // namespace nitro_onnx::core
