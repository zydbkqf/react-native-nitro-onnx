#pragma once

#include <string>
#include <string_view>

#include "TextErrors.hpp"

namespace nitro::onnx::text::assets {

// L3 of the capability model: what has actually been confirmed about a unit's
// bytes in this process. It is deliberately *not* part of the manifest - the
// manifest states what a unit is, this states what happened to it.
//
// The states and their legal transitions (design §9.5 "L3 的时机与迁移"):
//
//   Unverified ──ok──▶ Verified
//       │                 ▲
//       ├──retryable──▶ FailedRetryable ──retry ok──▶ Verified
//       │                 └──retry finds wrong bytes──▶ FailedPermanent
//       └──permanent──▶ FailedPermanent
//
// A permanent failure never returns to verified inside one process: a missing
// file or a hash mismatch is a fact about this build, and retrying it forever
// only hides an packaging error. A retryable failure must be able to become
// verified, otherwise Android's "extraction failed because the disk was full"
// would be sticky and `capabilities()` would keep lying after the user cleaned up.
enum class UnitVerificationState {
  Unverified,
  Verified,
  FailedPermanent,
  FailedRetryable,
};

// Wire-sized name, matching the TS union ("unverified" | "verified" |
// "failed-permanent" | "failed-retryable").
const char* unitVerificationStateName(UnitVerificationState state);

struct UnitFailure {
  std::string code;     // TextErrorCode wire name, e.g. "ASSET_INTEGRITY_MISMATCH"
  std::string message;
};

struct UnitVerification {
  UnitVerificationState state = UnitVerificationState::Unverified;
  UnitFailure failure;
};

// Process-wide because the units are: one extraction cache, one bundle, one set
// of bytes. Recording is idempotent and may happen from several threads (a
// component loads on whichever thread called it).
void recordUnitVerified(std::string_view unit);
// `AssetExtractFailed` is the only retryable code: the bytes may be fine and
// the destination unavailable. Everything else (missing, truncated, wrong hash)
// is a statement about the build.
void recordUnitFailure(std::string_view unit, TextErrorCode code, std::string message);

UnitVerification unitVerification(std::string_view unit);

// Test seam. Production code never resets: a process has one history.
void resetUnitVerificationForTesting();

}  // namespace nitro::onnx::text::assets