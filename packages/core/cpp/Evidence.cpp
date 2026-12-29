#include "internal/evidence.hpp"
#include "internal/ep_registry.hpp"

#include "common/json.hpp"

namespace nitro_onnx::core::detail {

namespace {
constexpr const char* kCpuProvider = "CPUExecutionProvider";
}  // namespace

const char* toString(EpBuildState state) noexcept {
  switch (state) {
    case EpBuildState::Compiled:
      return "compiled";
    case EpBuildState::Unavailable:
      return "unavailable";
  }
  return "unknown";
}

const char* toString(EpRuntimeState state) noexcept {
  switch (state) {
    case EpRuntimeState::Registered:
      return "registered";
    case EpRuntimeState::RegistrationFailed:
      return "registration-failed";
    case EpRuntimeState::InitializationFailed:
      return "initialization-failed";
    case EpRuntimeState::Ready:
      return "ready";
  }
  return "unknown";
}

const char* toString(EpExecutionState state) noexcept {
  switch (state) {
    case EpExecutionState::CpuOnly:
      return "cpu-only";
    case EpExecutionState::EpOnly:
      return "ep-only";
    case EpExecutionState::Mixed:
      return "mixed";
    case EpExecutionState::Unsupported:
      return "unsupported";
    case EpExecutionState::ExecutionFailed:
      return "execution-failed";
    case EpExecutionState::AssignmentNotVerified:
      return "operator-assignment-not-verified";
    case EpExecutionState::NotCollected:
      return "not-collected";
  }
  return "unknown";
}

EpExecutionState classifyExecution(const std::vector<std::string>& active,
                                   const std::string& target) {
  // The ORT 1.28 C API exposes only input/output device attribution, not a
  // node-level partition report. Attribution on the endpoints cannot prove
  // which EP computed the internal nodes: a target EP on an endpoint does not
  // mean the graph ran ep-only or mixed, and its absence does not mean
  // cpu-only. Until profiling, an EP log, or another node-level evidence
  // source is wired in, do not produce CpuOnly / EpOnly / Mixed from this
  // snapshot; the io attribution itself is recorded separately through
  // activeProviders().
  (void)active;
  (void)target;
  return EpExecutionState::AssignmentNotVerified;
}

NodePartition parseNodePartition(std::string_view traceJson) {
  NodePartition partition;
  const JsonValue root = parseJson(traceJson, "profiling trace");
  if (!root.isArray()) {
    return partition;
  }
  for (const JsonValue& event : root.items()) {
    if (!event.isObject()) {
      continue;
    }
    const JsonValue* cat = event.find("cat");
    if (cat == nullptr || !cat->isString() || cat->string() != "Node") {
      continue;
    }
    const JsonValue* args = event.find("args");
    const JsonValue* provider =
        (args != nullptr && args->isObject()) ? args->find("provider") : nullptr;
    if (provider == nullptr || !provider->isString() || provider->string().empty()) {
      ++partition.unattributedNodes;
      continue;
    }
    const std::string canonical = canonicalProviderNameOrEmpty(provider->string());
    if (canonical.empty()) {
      ++partition.unattributedNodes;
      continue;
    }
    ++partition.nodesByProvider[canonical];
  }
  return partition;
}

NodeClassification classifyExecutionByNodes(const NodePartition& partition,
                                             const std::string& target) {
  const NodeClassification unverifiable{EpExecutionState::AssignmentNotVerified,
                                        kReasonUnverifiable};
  const std::size_t total = partition.totalNodes();
  if (total == 0) {
    return {EpExecutionState::AssignmentNotVerified, kReasonNoNodeEvents};
  }
  // Nodes without a provider cannot be attributed; do not treat the remaining
  // attributed subset as the whole graph.
  if (partition.unattributedNodes > 0) {
    return {EpExecutionState::AssignmentNotVerified, kReasonUnattributedNodes};
  }

  std::size_t targetNodes = 0;
  std::size_t cpuNodes = 0;
  std::size_t otherNodes = 0;
  for (const auto& [provider, count] : partition.nodesByProvider) {
    if (provider == target) {
      targetNodes += count;
    } else if (provider == kCpuProvider) {
      cpuNodes += count;
    } else {
      otherNodes += count;
    }
  }

  // A non-CPU accelerator alongside the target is not the target+CPU Mixed
  // case; leave it unverified rather than guessing.
  if (otherNodes > 0) {
    return {EpExecutionState::AssignmentNotVerified, kReasonOtherNonCpuProvider};
  }

  if (targetNodes == 0) {
    if (cpuNodes == total) {
      return {EpExecutionState::CpuOnly, ""};
    }
    return unverifiable;
  }
  if (targetNodes == total) {
    return {EpExecutionState::EpOnly, ""};
  }
  if (targetNodes > 0 && cpuNodes > 0 && targetNodes + cpuNodes == total) {
    return {EpExecutionState::Mixed, ""};
  }
  return unverifiable;
}

}  // namespace nitro_onnx::core::detail

namespace nitro_onnx::core {

const char* toString(EpExecutionState state) noexcept {
  return detail::toString(state);
}

}  // namespace nitro_onnx::core
