#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "nitro_onnx/core/dtype.hpp"

namespace nitro_onnx::core {

struct TensorInfo {
  std::string name;

  // Valid only when isTensor is true.
  DType dtype = DType::Float32;
  // Shape as declared by the model. A dimension of -1 is dynamic.
  std::vector<int64_t> shape;
  // Same length as shape. Empty string when the dimension has no name.
  std::vector<std::string> symbols;

  bool isTensor = true;
  // ONNX type name for non-tensor entries, e.g. "sequence" or "map".
  std::string typeName;
};

// Read once when the session is created, in model input/output order.
struct ModelMetadata {
  std::vector<TensorInfo> inputs;
  std::vector<TensorInfo> outputs;
};

}  // namespace nitro_onnx::core
