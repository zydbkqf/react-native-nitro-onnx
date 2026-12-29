#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "nitro_onnx/core/export.hpp"

namespace nitro_onnx::core {

// How a target EP's nodes were placed, inferred from the profiling trace.
// Node-level partition is not exposed by the ORT 1.28 C API directly; the
// trace is read back after the session finishes profiling to build it.
enum class EpExecutionState {
  // Session created, no node was taken by the target EP; everything ran on ORT
  // CPU. Distinct from Unsupported: the model still ran.
  CpuOnly,
  // Every relevant compute node was taken by the target EP. Requires node-level
  // evidence; input/output attribution alone must not set this.
  EpOnly,
  // Both the target EP and ORT CPU EP actually executed nodes.
  Mixed,
  // The target EP could not satisfy the model and the session was refused or
  // could not be created. Distinct from CpuOnly: the model did not run.
  //
  // Reserved: the current build has no path that produces this state. Session
  // creation failure surfaces as a thrown ModelLoadFailed error and the Session
  // object is never constructed, so an Unsupported verdict cannot be read back.
  // The value is retained in the enum for the reserved load-failure evidence
  // contract; do not assume it is reachable today.
  Unsupported,
  // Session created, but the inference stage failed.
  //
  // Reserved: the current build reports a failed inference through a thrown
  // InferenceFailed error and does not persist an execution-failed verdict on
  // the session evidence. The value is retained for the reserved run-failure
  // evidence contract; do not assume it is reachable today.
  ExecutionFailed,
  // Evidence was collected but the assignment cannot be proven: another
  // non-CPU EP shares nodes, some nodes have no provider, or the trace could
  // not be parsed. Recorded instead of guessing EpOnly / Mixed.
  AssignmentNotVerified,
  // No node evidence was collected: profiling was disabled, or profiling has
  // not been finished yet. Distinct from AssignmentNotVerified, where a trace
  // existed but could not classify the placement.
  NotCollected,
};

// Node-level execution evidence for one requested execution provider.
struct ExecutionEvidence {
  // Canonical ORT provider name, e.g. "CoreMLExecutionProvider".
  std::string provider;
  // Classified placement state for this provider.
  EpExecutionState state = EpExecutionState::NotCollected;
  // Node events in the trace, including nodes with no usable provider. Zero
  // when no evidence was collected.
  std::size_t totalNodes = 0;
  // Nodes attributed to a specific provider (totalNodes minus unattributed
  // nodes). Zero when no evidence was collected.
  std::size_t attributedNodes = 0;
  // Why the evidence is unavailable: non-empty when state is NotCollected or
  // AssignmentNotVerified due to a readback/parse failure. Empty on success.
  std::string reason;
};

// Stable string form of an execution state, for logging and cross-boundary reports.
NITRO_ONNX_CORE_API const char* toString(EpExecutionState state) noexcept;

}  // namespace nitro_onnx::core
