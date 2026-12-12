#include "capability/CapabilityReport.hpp"

#include <algorithm>
#include <map>
#include <string_view>
#include <utility>

#include "assets/bundled_assets.hpp"
#include "base/lemma_key.hpp"
#include "assets/unit_verification.hpp"
#include "capability/capability_table.generated.hpp"

namespace nitro::onnx::text::capability {

namespace {

using assets::AssetManifest;
using assets::UnitVerificationState;

// Severity order from design §9.5: failed-permanent > failed-retryable >
// unverified > verified. Encoded as a number so "most severe wins" is one
// comparison instead of a chain of ifs that can disagree with itself.
int severity(Verification value) {
  switch (value) {
    case Verification::Verified:
      return 0;
    case Verification::Unverified:
      return 1;
    case Verification::FailedRetryable:
      return 2;
    case Verification::FailedPermanent:
      return 3;
  }
  return 3;
}

Verification verificationOf(UnitVerificationState state) {
  switch (state) {
    case UnitVerificationState::Unverified:
      return Verification::Unverified;
    case UnitVerificationState::Verified:
      return Verification::Verified;
    case UnitVerificationState::FailedPermanent:
      return Verification::FailedPermanent;
    case UnitVerificationState::FailedRetryable:
      return Verification::FailedRetryable;
  }
  return Verification::Unverified;
}

std::vector<std::string_view> splitUnits(std::string_view list) {
  std::vector<std::string_view> units;
  if (list.empty()) return units;
  std::size_t start = 0;
  while (start <= list.size()) {
    const std::size_t comma = list.find(',', start);
    const std::size_t end = comma == std::string_view::npos ? list.size() : comma;
    if (end > start) units.push_back(list.substr(start, end - start));
    if (comma == std::string_view::npos) break;
    start = comma + 1;
  }
  return units;
}

struct LanguageBuilder {
  LanguageCapability language;
  std::map<std::string, std::size_t, std::less<>> unitIndex;
  std::map<std::string, std::size_t, std::less<>> dimensionIndex;

  void touchUnit(const std::string& unit, const std::string& dimension, const AssetManifest* manifest) {
    auto found = unitIndex.find(unit);
    if (found == unitIndex.end()) {
      UnitCapability state;
      state.unit = unit;
      // L2: a declared unit that the shipped manifest does not carry was left out
      // of this build on purpose (or the declaration is ahead of the packaging).
      // Either way it is not available here and it is not a verification failure.
      const assets::AssetUnit* declared = manifest != nullptr ? manifest->unit(unit) : nullptr;
      state.availability = declared != nullptr ? BuildAvailability::Enabled : BuildAvailability::Disabled;
      if (declared != nullptr) {
        // The switch is frozen by the manifest and covered by its digest, so
        // reporting it is the only way a caller can tell two builds apart when
        // the bytes are identical.
        state.attributes.reserve(declared->attributes.size());
        for (const auto& attribute : declared->attributes) {
          state.attributes.push_back(attribute.first + "=" + attribute.second);
        }
      }
      if (state.availability == BuildAvailability::Enabled) {
        const assets::UnitVerification observed = assets::unitVerification(unit);
        state.verification = verificationOf(observed.state);
        if (state.verification == Verification::FailedPermanent ||
            state.verification == Verification::FailedRetryable) {
          state.failure = VerificationFailure{observed.failure.code, unit, observed.failure.message};
        }
      }
      found = unitIndex.emplace(unit, language.assets.size()).first;
      language.assets.push_back(std::move(state));
    }
    UnitCapability& entry = language.assets[found->second];
    if (std::find(entry.serves.begin(), entry.serves.end(), dimension) == entry.serves.end()) {
      entry.serves.push_back(dimension);
    }
  }
};

}  // namespace

const char* availabilityName(BuildAvailability value) {
  return value == BuildAvailability::Enabled ? "enabled" : "disabled";
}

const char* verificationName(Verification value) {
  switch (value) {
    case Verification::Unverified:
      return "unverified";
    case Verification::Verified:
      return "verified";
    case Verification::FailedPermanent:
      return "failed-permanent";
    case Verification::FailedRetryable:
      return "failed-retryable";
  }
  return "unverified";
}

DimensionCapability aggregateDimension(const std::string& dimension, const std::vector<UnitCapability>& units) {
  DimensionCapability result;
  result.dimension = dimension;
  result.verification = Verification::Verified;
  for (const UnitCapability& unit : units) {
    if (unit.availability == BuildAvailability::Disabled) result.availability = BuildAvailability::Disabled;
    if (severity(unit.verification) > severity(result.verification)) {
      result.verification = unit.verification;
      // The failure travels with the worst state, so "which file" never has to be
      // reconstructed from a message string.
      result.failure = unit.failure;
    }
  }
  return result;
}

bool LanguageCapability::full() const {
  // Every declared dimension must be both shipped and confirmed, and no declared
  // dimension may be missing data. `unverified` counts as not-full on purpose:
  // "we have not looked yet" is not "it works", and a capability query that
  // guesses optimistically is the bug this whole layer exists to avoid.
  for (const DimensionCapability& dimension : dimensions) {
    if (dimension.availability != BuildAvailability::Enabled) return false;
    if (dimension.verification != Verification::Verified) return false;
  }
  return pending.empty();
}

bool ComponentCapability::full() const {
  if (languages.empty()) return false;
  return std::all_of(languages.begin(), languages.end(),
                     [](const LanguageCapability& language) { return language.full(); });
}

std::vector<ComponentCapability> describeCapabilities() {
  const AssetManifest* manifest = assets::BundledAssets::manifest();

  std::vector<ComponentCapability> components;
  std::map<std::pair<std::string, std::string>, LanguageBuilder> builders;  // (component, language)
  // Declaration order, so a probe diff lines up with a manifest diff.
  std::vector<std::pair<std::string, std::string>> order;

  for (std::size_t index = 0; index < kCapabilityRowCount; ++index) {
    const CapabilityRow& row = kCapabilityRows[index];
    auto key = std::make_pair(std::string(row.component), std::string(row.language));
    auto inserted = builders.find(key);
    if (inserted == builders.end()) {
      LanguageBuilder fresh;
      fresh.language.language = row.language;
      inserted = builders.emplace(key, std::move(fresh)).first;
      order.push_back(key);
    }
    LanguageBuilder& builder = inserted->second;

    for (std::string_view unit : splitUnits(row.units)) {
      builder.touchUnit(std::string(unit), row.dimension, manifest);
    }

    if (row.pendingKind[0] != '\0') {
      builder.language.pending.push_back(PendingDimension{row.dimension, row.pendingKind, row.pendingReason});
      continue;
    }

    // Aggregate the dimension from its units. Availability is disabled if any
    // dependency is disabled; verification is the most severe.
    std::vector<UnitCapability> dependencies;
    for (std::string_view unit : splitUnits(row.units)) {
      const auto found = builder.unitIndex.find(unit);
      if (found != builder.unitIndex.end()) dependencies.push_back(builder.language.assets[found->second]);
    }
    builder.dimensionIndex[row.dimension] = builder.language.dimensions.size();
    builder.language.dimensions.push_back(aggregateDimension(row.dimension, dependencies));
  }

  for (const auto& entry : order) {
    const std::string& componentName = entry.first;
    auto component = std::find_if(components.begin(), components.end(),
                                  [&](const ComponentCapability& value) { return value.component == componentName; });
    if (component == components.end()) {
      components.push_back(ComponentCapability{componentName, std::nullopt, {}});
      component = std::prev(components.end());
    }
    auto builder = builders.find(entry);
    if (builder == builders.end()) continue;
    LanguageCapability& language = builder->second.language;
    // Feature lists come from their own table: they describe the language, not
    // one dimension, so they are attached once here rather than per row.
    for (std::size_t index = 0; index < kCapabilityFeatureRowCount; ++index) {
      const CapabilityFeatureRow& row = kCapabilityFeatureRows[index];
      if (componentName != row.component || language.language != row.language) continue;
      const auto assign = [](std::vector<std::string>& into, std::string_view list) {
        for (std::string_view item : splitUnits(list)) into.emplace_back(item);
      };
      assign(language.analyzeFeatures, row.analyze);
      assign(language.generateFeatures, row.generate);
      assign(language.paradigmFeatures, row.paradigm);
      break;
    }
    component->languages.push_back(std::move(language));
  }

  // Index identity, derived from the packaged bytes rather than from whatever a
  // caller has loaded: this report describes the build, and `indexInfo()` on the
  // object describes the instance. Components without an index table
  // (tokenizer, spell, cjk-spell, textrank) stay null, which is the truthful
  // answer and not a placeholder.
  if (manifest != nullptr) {
    for (ComponentCapability& component : components) {
      const char* unit = component.component == "inflector" ? "paradigm-en" : nullptr;
      if (unit == nullptr) continue;
      // By path, not by position: the unit also carries its licence text, and
      // `files` is sorted, so `front()` would hash the licence the day one is
      // added - silently, since it is still a sha256 of a shipped file.
      const assets::AssetFile* table =
          manifest->file(std::string(assets::kBundledParadigmPath));
      if (table == nullptr) continue;
      // The tie-break consults the packaged headword list when one ships, so the
      // build's identity covers both files and matches what load() computes for an
      // instance built from the same bytes.
      const assets::AssetFile* lexicon =
          manifest->file(std::string(assets::kBundledSpellEnDicPath));
      const std::string lexiconDigest = lexicon != nullptr ? lexicon->sha256 : std::string();
      component.indexRevision =
          deriveIndexRevision("nfc-then-lower", kLemmaUnicodeVersion, kLowercaseMappingDigest,
                              combineIndexDigests(table->sha256, lexiconDigest));
    }
  }

  return components;
}

}  // namespace nitro::onnx::text::capability