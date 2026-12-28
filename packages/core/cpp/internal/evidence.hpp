#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace nitro_onnx::core::detail {

// P3 §4.1 splits what a probe can say into four independent dimensions. They
// must not be folded into a single status string: "compiled" does not mean
// "ready", "ready" does not mean "the model ran on the accelerator", and a
// correct output does not prove node-level assignment.

// A. Build capability: whether this EP is compiled into the runtime binary.
enum class EpBuildState {
  Compiled,
  Unavailable,
};

// B. Runtime state: registration and initialization on the current device.
// The C API exposes no structured registration/init status, so the availability
// probe only resolves two reachable levels: the provider factory registered and
// the probe append passed (Ready), or registration/device/init probe failed
// (RegistrationFailed). Registered (factory present but not yet initialized)
// and InitializationFailed (factory present, init threw) are retained for the
// real session-creation path; the standalone probe cannot distinguish them yet.
enum class EpRuntimeState {
  Registered,
  RegistrationFailed,
  InitializationFailed,
  Ready,
};

// C. Model execution result for one EP on one model. Node-level partition is
// not exposed by the ORT 1.28 C API, so "ep-only" cannot be asserted from the
// input/output device attribution alone.
enum class EpExecutionState {
  // Session created, no node was taken by the target EP; everything ran on ORT
  // CPU. Distinct from Unsupported: the model still ran.
  CpuOnly,
  // Every relevant compute node was taken by the target EP. Require node-level
  // evidence; input/output attribution alone must not set this.
  EpOnly,
  // Both the target EP and ORT CPU EP actually executed nodes.
  Mixed,
  // The target EP cannot satisfy the model and the session was refused or could
  // not be created. Distinct from CpuOnly: the model did not run.
  Unsupported,
  // Session created, but the inference stage failed.
  ExecutionFailed,
  // Node/device assignment evidence is not available in this build/runtime.
  // Recorded instead of guessing EpOnly or Mixed.
  AssignmentNotVerified,
};

const char* toString(EpBuildState state) noexcept;
const char* toString(EpRuntimeState state) noexcept;
const char* toString(EpExecutionState state) noexcept;

// Classifies the execution state for one EP on one model from input/output
// attribution only.
//
// `active` is the EP names ORT attributes to inputs/outputs (the existing
// activeProviders() snapshot); `target` is the canonical target EP name.
//
// The C API exposes input/output device attribution only, not a node partition
// report. Endpoint attribution cannot prove node-level assignment: the target
// appearing on an endpoint does not establish ep-only or mixed execution, and
// its absence does not establish cpu-only. This classifier therefore always
// returns AssignmentNotVerified; node-level evidence goes through
// classifyExecutionByNodes instead. The io attribution snapshot stays
// available through activeProviders() as a separate, independent record.
EpExecutionState classifyExecution(const std::vector<std::string>& active,
                                   const std::string& target);

// Node-level evidence: how many profiling Node events ran on each provider.
// A CoreML/NNAPI subgraph is compiled into one fused node, so its internal
// operators are not individually visible; the partition counts fused subgraph
// nodes the same way it counts standalone CPU nodes.
struct NodePartition {
  std::unordered_map<std::string, std::size_t> nodesByProvider;

  std::size_t totalNodes() const noexcept {
    std::size_t total = 0;
    for (const auto& [provider, count] : nodesByProvider) {
      total += count;
    }
    return total;
  }
};

// Parses an ORT profiling trace (Chrome trace event JSON) into a per-provider
// Node-event partition. Malformed JSON throws Error(InvalidArgument). Events
// without a usable `cat`/`args.provider` are skipped; a trace with no Node
// events yields an empty partition.
NodePartition parseNodePartition(std::string_view traceJson);

// Classifies from node-level evidence, as opposed to the io-attribution
// classifyExecution above. An empty partition stays AssignmentNotVerified.
EpExecutionState classifyExecutionByNodes(const NodePartition& partition,
                                          const std::string& target);

}  // namespace nitro_onnx::core::detail
