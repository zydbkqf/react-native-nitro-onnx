#pragma once

#include <optional>
#include <string>
#include <vector>

namespace nitro::onnx::text::capability {

// The runtime answer behind `capabilities()`. Three layers meet here and none of
// them may overwrite the other (design §9.5):
//
//   L1 scope          compiled in from assets/capability-manifest.json
//                     (cpp/capability/capability_table.generated.hpp)
//   L2 build enabled  a unit is enabled when the shipped manifest declares it,
//                     disabled when the declaration names a unit the build did
//                     not package
//   L3 verified       assets/unit_verification, written by BundledAssets::resolve
//
// `availableComponents()` keeps its old "is it compiled" meaning; this is the
// "to what degree does it work right now" answer, and it is allowed to say
// `partial` for a component that is present and running.
enum class BuildAvailability {
  Enabled,
  Disabled,
};

enum class Verification {
  Unverified,
  Verified,
  FailedPermanent,
  FailedRetryable,
};

const char* availabilityName(BuildAvailability value);
const char* verificationName(Verification value);

// `verificationError` is not a generic "something went wrong": it names the unit
// whose bytes were wrong. It is absent for `disabled` units - there the reason is
// already `availability`, and repeating it as an error code would encode one fact
// twice.
struct VerificationFailure {
  std::string code;
  std::string assetUnit;
  std::string message;
};

struct UnitCapability {
  std::string unit;
  std::vector<std::string> serves;  // dimension names that depend on this unit
  BuildAvailability availability = BuildAvailability::Enabled;
  Verification verification = Verification::Unverified;
  std::optional<VerificationFailure> failure;
  // Unit-level switches frozen by the asset manifest (e.g. `yoFolding`). Flattened
  // into `name=value` because a string-keyed map with mixed value types has no
  // faithful Nitro representation.
  std::vector<std::string> attributes;
};

struct DimensionCapability {
  std::string dimension;
  BuildAvailability availability = BuildAvailability::Enabled;
  Verification verification = Verification::Unverified;
  std::optional<VerificationFailure> failure;
};

// A declared dimension whose data is absent. Kept separate from
// `DimensionCapability` so a gap cannot be mistaken for a status: `not-implemented`
// and `failed-retryable` call for opposite actions.
struct PendingDimension {
  std::string dimension;
  std::string kind;
  std::string reason;
};

struct LanguageCapability {
  std::string language;
  std::vector<UnitCapability> assets;
  std::vector<DimensionCapability> dimensions;
  std::vector<PendingDimension> pending;
  // v1 declares no morphological features: the inflector does not exist yet, and
  // an empty list is the truthful answer. When it lands these must stay
  // "participates in at least one path", never "any combination works".
  std::vector<std::string> analyzeFeatures;
  std::vector<std::string> generateFeatures;
  std::vector<std::string> paradigmFeatures;

  bool full() const;
};

struct ComponentCapability {
  std::string component;
  std::optional<std::string> indexRevision;  // inflector only; null means no index table
  std::vector<LanguageCapability> languages;

  bool full() const;
};

// The one aggregation rule, exposed so the golden table in
// assets/capability-aggregation-golden.json can drive it directly instead of the
// runtime keeping a second copy of the truth (design §9.5, the golden's own
// comment asks for exactly this).
DimensionCapability aggregateDimension(const std::string& dimension, const std::vector<UnitCapability>& units);

// Reads the shipped manifest through BundledAssets and the per-unit states from
// assets/unit_verification. A build with no bundle reports every declared unit as
// disabled instead of throwing: the question is "what works here", and "nothing
// ships" is a legitimate answer to it.
std::vector<ComponentCapability> describeCapabilities();

}  // namespace nitro::onnx::text::capability