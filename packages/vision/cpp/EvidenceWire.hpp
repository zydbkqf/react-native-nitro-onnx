#pragma once

#include <string>
#include <vector>

#include "nitrogen/generated/shared/c++/EvidenceState.hpp"
#include "nitrogen/generated/shared/c++/ExecutionEvidence.hpp"

#include "nitro_onnx/core/execution_evidence.hpp"

namespace margelo::nitro::onnx::vision {

inline EvidenceState mapEvidenceState(::nitro_onnx::core::EpExecutionState state) {
  using S = ::nitro_onnx::core::EpExecutionState;
  switch (state) {
    case S::CpuOnly: return EvidenceState::CPU_ONLY;
    case S::EpOnly: return EvidenceState::EP_ONLY;
    case S::Mixed: return EvidenceState::MIXED;
    case S::Unsupported: return EvidenceState::UNSUPPORTED;
    case S::ExecutionFailed: return EvidenceState::EXECUTION_FAILED;
    case S::AssignmentNotVerified: return EvidenceState::OPERATOR_ASSIGNMENT_NOT_VERIFIED;
    case S::NotCollected: return EvidenceState::NOT_COLLECTED;
  }
  return EvidenceState::OPERATOR_ASSIGNMENT_NOT_VERIFIED;
}

inline void appendSpecEvidence(
    std::vector<ExecutionEvidence>& out,
    const std::vector<::nitro_onnx::core::ExecutionEvidence>& evidence) {
  out.reserve(out.size() + evidence.size());
  for (const auto& item : evidence) {
    out.emplace_back(item.provider, mapEvidenceState(item.state),
                     static_cast<double>(item.totalNodes),
                     static_cast<double>(item.attributedNodes), item.reason);
  }
}

inline std::vector<ExecutionEvidence> toSpecEvidence(
    const std::vector<::nitro_onnx::core::ExecutionEvidence>& evidence) {
  std::vector<ExecutionEvidence> result;
  appendSpecEvidence(result, evidence);
  return result;
}

}  // namespace margelo::nitro::onnx::vision
