#pragma once

#include <cstddef>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "internal/evidence.hpp"
#include "internal/ort_handle.hpp"
#include "nitro_onnx/core/metadata.hpp"

namespace nitro_onnx::core::detail {

struct SessionImpl {
  // Serializes run() against finishProfiling()/executionEvidence() on this
  // handle. Lives in the impl so it moves together with the session; the
  // Session handle itself stays move-only and destruction/move still require
  // that no other thread is calling into it.
  mutable std::mutex mutex_;

  SessionPtr session;
  ModelMetadata metadata;
  std::unordered_map<std::string, size_t> inputIndex;
  std::unordered_map<std::string, size_t> outputIndex;
  std::vector<std::string> activeProviders;

  // Set when profiling is enabled; empty once the trace has been read back on
  // destruction. The node partition is the node-level evidence source; it is
  // absent when profiling was off or the trace could not be read back.
  std::optional<std::string> profilingPrefix;
  // True when a prefix was requested but the platform could not resolve a
  // writable root, so profiling was deliberately kept off (see SessionOptions).
  bool profilingPathUnavailable = false;
  std::optional<NodePartition> profilingPartition;

  // True once the trace has been ended and read back, so an explicit
  // finishProfiling() and the destructor do not read it twice.
  bool profilingFinished = false;
  // Non-empty when the trace could not be ended, read back or parsed. Kept
  // separate from an empty partition so the evidence path can tell "the trace
  // has no nodes" apart from "evidence could not be collected".
  std::string profilingError;

  // Requested non-CPU EPs (canonical names), used to classify the read-back
  // node partition. executionByNodes holds the node-level classification per
  // target EP; populated after profiling read-back, absent otherwise.
  std::vector<std::string> requestedEps;
  std::unordered_map<std::string, NodeClassification> executionByNodes;
};

}  // namespace nitro_onnx::core::detail
