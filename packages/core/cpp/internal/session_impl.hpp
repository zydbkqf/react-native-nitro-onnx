#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "internal/evidence.hpp"
#include "internal/ort_handle.hpp"
#include "nitro_onnx/core/metadata.hpp"

namespace nitro_onnx::core::detail {

struct SessionImpl {
  SessionPtr session;
  ModelMetadata metadata;
  std::unordered_map<std::string, size_t> inputIndex;
  std::unordered_map<std::string, size_t> outputIndex;
  std::vector<std::string> activeProviders;

  // Set when profiling is enabled; empty once the trace has been read back on
  // destruction. The node partition is the node-level evidence source; it is
  // absent when profiling was off or the trace could not be read back.
  std::optional<std::string> profilingPrefix;
  std::optional<NodePartition> profilingPartition;

  // Requested non-CPU EPs (canonical names), used to classify the read-back
  // node partition. executionByNodes holds the node-level classification per
  // target EP; populated after profiling read-back, absent otherwise.
  std::vector<std::string> requestedEps;
  std::unordered_map<std::string, EpExecutionState> executionByNodes;
};

}  // namespace nitro_onnx::core::detail
