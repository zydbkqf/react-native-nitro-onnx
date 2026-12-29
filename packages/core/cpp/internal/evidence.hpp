#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "nitro_onnx/core/execution_evidence.hpp"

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

// C. Model execution result for one EP on one model. The public enum lives in
// core/execution_evidence.hpp; the alias keeps the detail:: prefix working
// internally without a second copy of the values.
using EpExecutionState = core::EpExecutionState;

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

  // Node events that carry no usable `args.provider`. Their provider is unknown,
  // so they cannot be attributed to any EP; they are still counted in
  // totalNodes() so a missing provider does not silently shrink the denominator.
  std::size_t unattributedNodes = 0;

  std::size_t totalNodes() const noexcept {
    std::size_t total = unattributedNodes;
    for (const auto& [provider, count] : nodesByProvider) {
      total += count;
    }
    return total;
  }
};

// Parses an ORT profiling trace (Chrome trace event JSON) into a per-provider
// Node-event partition. Malformed JSON throws Error(InvalidArgument). Events
// without a usable `cat` are skipped; a Node event without a usable
// `args.provider`, or whose provider does not normalize to a known EP,
// increments unattributedNodes. A trace with no Node events yields an empty
// partition.
NodePartition parseNodePartition(std::string_view traceJson);

// Classifies from node-level evidence, as opposed to the io-attribution
// classifyExecution above. An empty partition stays AssignmentNotVerified.
//
// The old "target absent means CPU-only" assumption is wrong: ORT may place
// the graph on another accelerator (e.g. XNNPACK) rather than CPU. Likewise a
// target EP alongside a non-CPU accelerator is not the target+CPU Mixed case.
// CpuOnly / EpOnly / Mixed are reported only when every node is attributed and
// the partition matches that explicit case; any unattributed node or any other
// non-CPU EP falls back to AssignmentNotVerified rather than being guessed.
//
// `reason` is a stable, contract-visible short token explaining an
// AssignmentNotVerified verdict (no node events, unattributed nodes, another
// non-CPU EP, or an unverifiable fallback). It stays empty on a concrete
// CpuOnly / EpOnly / Mixed verdict; ORT free-form error text is not exposed here.
struct NodeClassification {
  EpExecutionState state = EpExecutionState::AssignmentNotVerified;
  const char* reason = "";
};

// Stable reason tokens for an AssignmentNotVerified verdict. Kept narrow so the
// JS side can switch on them without parsing free-form ORT text.
constexpr const char* kReasonNoNodeEvents = "no_node_events";
constexpr const char* kReasonUnattributedNodes = "unattributed_nodes_present";
constexpr const char* kReasonOtherNonCpuProvider = "other_non_cpu_provider_present";
constexpr const char* kReasonUnverifiable = "assignment_not_verifiable";
constexpr const char* kReasonProfilingPathUnavailable = "profiling_path_unavailable";

NodeClassification classifyExecutionByNodes(const NodePartition& partition,
                                           const std::string& target);

}  // namespace nitro_onnx::core::detail
