#include "nitro_onnx/core/dtype.hpp"

#include <cstddef>

namespace nitro_onnx::core {

size_t elementSize(DType dtype) noexcept {
  switch (dtype) {
    case DType::Float32:
    case DType::Int32:
    case DType::UInt32:
      return 4;
    case DType::Float16:
    case DType::Int16:
    case DType::UInt16:
      return 2;
    case DType::Float64:
    case DType::Int64:
      return 8;
    case DType::Int8:
    case DType::UInt8:
    case DType::Bool:
      return 1;
  }
  return 0;
}

const char* toString(DType dtype) noexcept {
  switch (dtype) {
    case DType::Float32:
      return "float32";
    case DType::Float16:
      return "float16";
    case DType::Float64:
      return "float64";
    case DType::Int8:
      return "int8";
    case DType::UInt8:
      return "uint8";
    case DType::Int16:
      return "int16";
    case DType::UInt16:
      return "uint16";
    case DType::Int32:
      return "int32";
    case DType::UInt32:
      return "uint32";
    case DType::Int64:
      return "int64";
    case DType::Bool:
      return "bool";
  }
  return "unknown";
}

}  // namespace nitro_onnx::core
