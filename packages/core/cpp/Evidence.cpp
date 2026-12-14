#include "internal/evidence.hpp"

#include <algorithm>

namespace nitro_onnx::core::detail {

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
  }
  return "unknown";
}

namespace {

bool contains(const std::vector<std::string>& providers, const std::string& target) {
  return std::find(providers.begin(), providers.end(), target) != providers.end();
}

}  // namespace

EpExecutionState classifyExecution(const std::vector<std::string>& active,
                                   const std::string& target) {
  // No device attribution at all: the runtime exposed no device for the
  // session. Node assignment cannot be read, so do not guess.
  if (active.empty()) {
    return EpExecutionState::AssignmentNotVerified;
  }

  const bool targetPresent = contains(active, target);
  const bool cpuPresent = contains(active, "CPUExecutionProvider");

  if (targetPresent && cpuPresent) {
    // Input/output attribution lists both: by the conservative reading this is
    // a mixed split. EpOnly would need node-level evidence the C API does not
    // provide, so it is never returned from here.
    return EpExecutionState::Mixed;
  }
  if (targetPresent) {
    // Target attributed, CPU not listed for these endpoints. Still not proof
    // every node went to the EP; mark the partition unverified rather than
    // promoting this to EpOnly.
    return EpExecutionState::AssignmentNotVerified;
  }
  // Target absent: endpoints are attributed to CPU, so the model ran CPU-only.
  return EpExecutionState::CpuOnly;
}

}  // namespace nitro_onnx::core::detail
