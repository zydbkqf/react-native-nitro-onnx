#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "internal/ort_handle.hpp"
#include "nitro_onnx/core/metadata.hpp"

namespace nitro_onnx::core::detail {

struct SessionImpl {
  SessionPtr session;
  ModelMetadata metadata;
  std::unordered_map<std::string, size_t> inputIndex;
  std::unordered_map<std::string, size_t> outputIndex;
  std::vector<std::string> activeProviders;
};

}  // namespace nitro_onnx::core::detail
