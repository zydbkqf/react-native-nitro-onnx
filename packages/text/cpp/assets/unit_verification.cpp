#include "assets/unit_verification.hpp"

#include <map>
#include <mutex>
#include <utility>

namespace nitro::onnx::text::assets {

namespace {

struct Registry {
  std::mutex mutex;
  std::map<std::string, UnitVerification, std::less<>> units;
};

Registry& registry() {
  static Registry instance;
  return instance;
}

}  // namespace

const char* unitVerificationStateName(UnitVerificationState state) {
  switch (state) {
    case UnitVerificationState::Unverified:
      return "unverified";
    case UnitVerificationState::Verified:
      return "verified";
    case UnitVerificationState::FailedPermanent:
      return "failed-permanent";
    case UnitVerificationState::FailedRetryable:
      return "failed-retryable";
  }
  return "unverified";
}

void recordUnitVerified(std::string_view unit) {
  Registry& current = registry();
  const std::lock_guard<std::mutex> lock(current.mutex);
  UnitVerification& entry = current.units[std::string(unit)];
  // A permanent failure is a statement about this build; a later success cannot
  // come from the same bytes, so overwriting it would erase the packaging error
  // the caller needs to see. Retryable failures are exactly the ones allowed to
  // heal.
  if (entry.state == UnitVerificationState::FailedPermanent) return;
  entry.state = UnitVerificationState::Verified;
  entry.failure = UnitFailure{};
}

void recordUnitFailure(std::string_view unit, TextErrorCode code, std::string message) {
  const bool permanent = code != TextErrorCode::AssetExtractFailed;
  const std::string wire = textErrorCodeName(code);
  Registry& current = registry();
  const std::lock_guard<std::mutex> lock(current.mutex);
  UnitVerification& entry = current.units[std::string(unit)];
  // Permanent outranks retryable: once the bytes are known to be wrong, a
  // later transient error does not make them right.
  if (entry.state == UnitVerificationState::FailedPermanent) {
    if (permanent) {
      entry.failure = UnitFailure{wire, std::move(message)};
    }
    return;
  }
  entry.state = permanent ? UnitVerificationState::FailedPermanent : UnitVerificationState::FailedRetryable;
  entry.failure = UnitFailure{wire, std::move(message)};
}

UnitVerification unitVerification(std::string_view unit) {
  Registry& current = registry();
  const std::lock_guard<std::mutex> lock(current.mutex);
  const auto found = current.units.find(unit);
  return found == current.units.end() ? UnitVerification{} : found->second;
}

void resetUnitVerificationForTesting() {
  Registry& current = registry();
  const std::lock_guard<std::mutex> lock(current.mutex);
  current.units.clear();
}

}  // namespace nitro::onnx::text::assets