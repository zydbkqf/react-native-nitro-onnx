// ------------------------------------------------------------------------------
// Mapping between the JavaScript tensor dtypes and core::DType.
//
// Kept in one place so the two enumerations cannot drift: adding an element
// type means adding a row here, and the compiler points at the switch.
// ------------------------------------------------------------------------------
#pragma once

#include <stdexcept>
#include <string>

#include "TensorDType.hpp"
#include "nitro_onnx/core/dtype.hpp"

namespace margelo::nitro::onnx::session {

namespace core = nitro_onnx::core;

inline core::DType toCoreDType(TensorDType dtype) {
  using core::DType;
  switch (dtype) {
    case TensorDType::FLOAT32:
      return DType::Float32;
    case TensorDType::FLOAT16:
      return DType::Float16;
    case TensorDType::FLOAT64:
      return DType::Float64;
    case TensorDType::INT8:
      return DType::Int8;
    case TensorDType::UINT8:
      return DType::UInt8;
    case TensorDType::INT16:
      return DType::Int16;
    case TensorDType::UINT16:
      return DType::UInt16;
    case TensorDType::INT32:
      return DType::Int32;
    case TensorDType::UINT32:
      return DType::UInt32;
    case TensorDType::INT64:
      return DType::Int64;
    case TensorDType::BOOL:
      return DType::Bool;
  }
  throw std::invalid_argument("Unsupported tensor dtype");
}

inline TensorDType fromCoreDType(core::DType dtype) {
  using core::DType;
  switch (dtype) {
    case DType::Float32:
      return TensorDType::FLOAT32;
    case DType::Float16:
      return TensorDType::FLOAT16;
    case DType::Float64:
      return TensorDType::FLOAT64;
    case DType::Int8:
      return TensorDType::INT8;
    case DType::UInt8:
      return TensorDType::UINT8;
    case DType::Int16:
      return TensorDType::INT16;
    case DType::UInt16:
      return TensorDType::UINT16;
    case DType::Int32:
      return TensorDType::INT32;
    case DType::UInt32:
      return TensorDType::UINT32;
    case DType::Int64:
      return TensorDType::INT64;
    case DType::Bool:
      return TensorDType::BOOL;
  }
  throw std::invalid_argument("Core reported a dtype JavaScript cannot represent: " +
                              std::string(core::toString(dtype)));
}

}  // namespace margelo::nitro::onnx::session
