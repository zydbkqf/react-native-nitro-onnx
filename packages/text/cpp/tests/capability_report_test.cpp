// What `capabilities()` answers, and the two rules that are easy to get wrong:
//
//   1. aggregation - a disabled unit disables the dimension regardless of
//      verification, and verification picks the most severe state, naming the
//      unit that caused it. The expectations live in
//      assets/capability-aggregation-golden.json and are read from there: the
//      golden is the spec, so a second copy of the truth in this file would let
//      the two drift.
//   2. the L2/L3 split - "left out of this build" and "the bytes are wrong" are
//      different answers and must never collapse into one status, because the
//      caller's reaction differs (rebuild vs retry).
//
// The report is built from the compiled-in capability table, so the second half
// of this test also pins the shape of the shipped declaration: tokenizer and
// segment are full once the dictionaries verify, and everything with a declared
// gap stays partial.

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "TextErrors.hpp"
#include "assets/asset_manifest.hpp"
#include "assets/asset_resolver.hpp"
#include "assets/bundled_assets.hpp"
#include "assets/json.hpp"
#include "assets/unit_verification.hpp"
#include "base/lemma_key.hpp"
#include "base/sha256.hpp"
#include "capability/CapabilityReport.hpp"

using nitro::onnx::text::TextErrorCode;
using nitro::onnx::text::TextException;
using nitro::onnx::text::assets::AssetFile;
using nitro::onnx::text::assets::AssetManifest;
using nitro::onnx::text::assets::AssetUnit;
using nitro::onnx::text::assets::BundledAssets;
using nitro::onnx::text::assets::JsonValue;
using nitro::onnx::text::assets::RootedFileAssetResolver;
using namespace nitro::onnx::text::capability;

namespace {

namespace fs = std::filesystem;

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& what) {
  ++checks;
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

constexpr const char* kFakeDigest = "0000000000000000000000000000000000000000000000000000000000000000";

void writeFile(const fs::path& path, const std::string& bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream stream(path, std::ios::binary | std::ios::trunc);
  stream.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

AssetManifest manifestWithJieba(const fs::path& root, const std::string& bytes) {
  writeFile(root / "dict/jieba/jieba.dict.utf8", bytes);
  AssetFile file;
  file.path = "dict/jieba/jieba.dict.utf8";
  file.bytes = bytes.size();
  file.sha256 = nitro::onnx::text::sha256Hex(bytes);
  AssetUnit unit;
  unit.unit = "dict-jieba";
  unit.component = "tokenizer";
  unit.languages = {"zh"};
  unit.files = {file};
  return AssetManifest::fromUnits({unit}, kFakeDigest);
}

void install(const AssetManifest& manifest, const fs::path& root) {
  BundledAssets::installForTesting(std::make_shared<const AssetManifest>(manifest),
                                   std::make_shared<RootedFileAssetResolver>(manifest, root.string()));
}

const LanguageCapability* languageOf(const std::vector<ComponentCapability>& report, const std::string& component,
                                     const std::string& language) {
  for (const ComponentCapability& entry : report) {
    if (entry.component != component) continue;
    for (const LanguageCapability& value : entry.languages) {
      if (value.language == language) return &value;
    }
  }
  return nullptr;
}

const DimensionCapability* dimensionOf(const LanguageCapability& language, const std::string& dimension) {
  for (const DimensionCapability& value : language.dimensions) {
    if (value.dimension == dimension) return &value;
  }
  return nullptr;
}

const UnitCapability* unitOf(const LanguageCapability& language, const std::string& unit) {
  for (const UnitCapability& value : language.assets) {
    if (value.unit == unit) return &value;
  }
  return nullptr;
}

Verification verificationFromName(const std::string& name) {
  if (name == "verified") return Verification::Verified;
  if (name == "failed-permanent") return Verification::FailedPermanent;
  if (name == "failed-retryable") return Verification::FailedRetryable;
  return Verification::Unverified;
}

BuildAvailability availabilityFromName(const std::string& name) {
  return name == "disabled" ? BuildAvailability::Disabled : BuildAvailability::Enabled;
}

// Reads assets/capability-aggregation-golden.json - the same file
// check:capability-manifest runs through the JS reference aggregator.
void testAggregationGolden() {
  const fs::path goldenPath = fs::path(NITRO_ONNX_TEXT_ASSET_DIR) / "capability-aggregation-golden.json";
  std::ifstream stream(goldenPath, std::ios::binary);
  check(stream.good(), "golden file is readable: " + goldenPath.string());
  if (!stream.good()) return;
  const std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
  const JsonValue golden = nitro::onnx::text::assets::parseJson(text, "capability-aggregation-golden.json");
  const JsonValue* cases = golden.find("cases");
  check(cases != nullptr && cases->isArray(), "golden has a cases array");
  if (cases == nullptr) return;
  check(cases->items().size() >= 6, "golden carries the documented cases");

  for (const JsonValue& testCase : cases->items()) {
    const JsonValue* name = testCase.find("name");
    const JsonValue* units = testCase.find("units");
    const JsonValue* expect = testCase.find("expect");
    check(name != nullptr && units != nullptr && expect != nullptr, "golden case is complete");
    if (name == nullptr || units == nullptr || expect == nullptr) continue;
    const std::string label = name->string();

    std::vector<UnitCapability> inputs;
    for (const JsonValue& unit : units->items()) {
      UnitCapability state;
      state.unit = unit.find("unit")->string();
      state.availability = availabilityFromName(unit.find("availability")->string());
      state.verification = verificationFromName(unit.find("verification")->string());
      if (state.verification == Verification::FailedPermanent ||
          state.verification == Verification::FailedRetryable) {
        state.failure = VerificationFailure{"ASSET_INTEGRITY_MISMATCH", state.unit, "golden"};
      }
      inputs.push_back(std::move(state));
    }

    const DimensionCapability actual = aggregateDimension("dimension", inputs);
    check(availabilityName(actual.availability) == expect->find("availability")->string(),
          label + ": availability");
    check(verificationName(actual.verification) == expect->find("verification")->string(), label + ": verification");

    const JsonValue* expectedUnit = expect->find("errorUnit");
    const std::string actualUnit = actual.failure.has_value() ? actual.failure->assetUnit : std::string();
    const std::string wantedUnit = expectedUnit == nullptr || expectedUnit->isNull() ? std::string()
                                                                                    : expectedUnit->string();
    check(actualUnit == wantedUnit, label + ": errorUnit");
  }
}

void testNoBundle() {
  BundledAssets::resetForTesting();
  nitro::onnx::text::assets::resetUnitVerificationForTesting();

  const std::vector<ComponentCapability> report = describeCapabilities();
  check(!report.empty(), "a build with no bundle still describes the declaration");

  const LanguageCapability* zh = languageOf(report, "tokenizer", "zh");
  check(zh != nullptr, "tokenizer/zh is declared");
  if (zh != nullptr) {
    const UnitCapability* unit = unitOf(*zh, "dict-jieba");
    check(unit != nullptr, "tokenizer/zh names dict-jieba");
    if (unit != nullptr) {
      check(unit->availability == BuildAvailability::Disabled, "no bundle makes the unit disabled");
      check(unit->verification == Verification::Unverified, "a disabled unit is not called unverified-by-failure");
      check(!unit->failure.has_value(), "a disabled unit carries no verification error");
    }
    const DimensionCapability* dimension = dimensionOf(*zh, "tokenize");
    check(dimension != nullptr && dimension->availability == BuildAvailability::Disabled,
          "the dimension inherits the disabled unit");
    check(!zh->full(), "tokenizer/zh is partial without a bundle");
  }
}

void testVerifiedBundle() {
  const fs::path root = fs::path(NITRO_ONNX_TEXT_TEST_TMP) / "capability_verified";
  fs::remove_all(root);
  const AssetManifest manifest = manifestWithJieba(root, "main dictionary");
  install(manifest, root);
  nitro::onnx::text::assets::resetUnitVerificationForTesting();

  // Before anyone resolves anything the unit is enabled but unverified, and that
  // must read as partial: "we have not looked" is not "it works".
  {
    const std::vector<ComponentCapability> report = describeCapabilities();
    const LanguageCapability* zh = languageOf(report, "tokenizer", "zh");
    check(zh != nullptr, "tokenizer/zh is declared with a bundle");
    if (zh != nullptr) {
      const UnitCapability* unit = unitOf(*zh, "dict-jieba");
      check(unit != nullptr && unit->availability == BuildAvailability::Enabled, "the unit is enabled");
      check(unit != nullptr && unit->verification == Verification::Unverified, "nobody has verified it yet");
      check(!zh->full(), "unverified is not full");
    }
  }

  // Resolving a file in the unit is the observation that flips it.
  BundledAssets::resolve("dict/jieba/jieba.dict.utf8");
  {
    const std::vector<ComponentCapability> report = describeCapabilities();
    const LanguageCapability* zh = languageOf(report, "tokenizer", "zh");
    check(zh != nullptr, "tokenizer/zh still declared");
    if (zh != nullptr) {
      const UnitCapability* unit = unitOf(*zh, "dict-jieba");
      check(unit != nullptr && unit->verification == Verification::Verified, "resolving verifies the unit");
      const DimensionCapability* dimension = dimensionOf(*zh, "tokenize");
      check(dimension != nullptr && dimension->verification == Verification::Verified,
            "the dimension aggregates to verified");
      check(dimension != nullptr && !dimension->failure.has_value(), "a verified dimension has no error");
    }

    // tokenizer and segment depend on the same unit, so both become full; every
    // component with a declared gap stays partial.
    for (const ComponentCapability& component : report) {
      const bool gapFree = component.component == "tokenizer" || component.component == "segment";
      check(component.full() == gapFree, "component status: " + component.component);
    }
    const LanguageCapability* spellZh = languageOf(report, "spell", "zh");
    check(spellZh != nullptr, "spell/zh is declared");
    if (spellZh != nullptr) {
      const DimensionCapability* check_dimension = dimensionOf(*spellZh, "check");
      check(check_dimension != nullptr && check_dimension->verification == Verification::Verified,
            "spell/zh check uses the same verified unit");
      // suggest is a live dimension now, not a pending one, but this fixture only
      // carries dict-jieba: the confusion set and the pinyin table are absent
      // units, so the dimension exists and is not full.
      const DimensionCapability* suggest = dimensionOf(*spellZh, "suggest");
      check(suggest != nullptr, "spell/zh suggest is a declared dimension");
      check(suggest != nullptr && suggest->verification != Verification::Verified,
            "suggest is not verified while two of its units are absent");
      check(spellZh->pending.empty(), "spell/zh has no pending dimension left");
      check(!spellZh->full(), "spell/zh is partial without all three units");
    }
  }
}

void testFailureStates() {
  // A missing file is permanent: the declaration and the build disagree, and no
  // amount of retrying changes which bytes are packaged.
  {
    const fs::path root = fs::path(NITRO_ONNX_TEXT_TEST_TMP) / "capability_missing";
    fs::remove_all(root);
    const AssetManifest manifest = manifestWithJieba(root, "main dictionary");
    install(manifest, root);
    nitro::onnx::text::assets::resetUnitVerificationForTesting();
    fs::remove(root / "dict/jieba/jieba.dict.utf8");

    bool threw = false;
    try {
      BundledAssets::resolve("dict/jieba/jieba.dict.utf8");
    } catch (const TextException&) {
      threw = true;
    }
    check(threw, "resolving a deleted file throws");

    const std::vector<ComponentCapability> report = describeCapabilities();
    const LanguageCapability* zh = languageOf(report, "tokenizer", "zh");
    check(zh != nullptr, "tokenizer/zh still declared after a failure");
    if (zh != nullptr) {
      const UnitCapability* unit = unitOf(*zh, "dict-jieba");
      check(unit != nullptr && unit->verification == Verification::FailedPermanent, "a missing file is permanent");
      check(unit != nullptr && unit->failure.has_value(), "the failure is reported");
      if (unit != nullptr && unit->failure.has_value()) {
        check(unit->failure->code == "ASSET_NOT_FOUND", "the failure carries the wire code");
        check(unit->failure->assetUnit == "dict-jieba", "the failure names the unit");
        check(!unit->failure->message.empty(), "the failure keeps the resolver's message");
      }
      const DimensionCapability* dimension = dimensionOf(*zh, "tokenize");
      check(dimension != nullptr && dimension->verification == Verification::FailedPermanent,
            "the dimension inherits the permanent failure");
      check(dimension != nullptr && dimension->failure.has_value() && dimension->failure->assetUnit == "dict-jieba",
            "the dimension's error points at the unit");
      check(!zh->full(), "a failed unit is not full");
    }
  }

  // Retryable failures must be able to heal: Android extracts on first use, and a
  // full disk is not a statement about the package.
  {
    nitro::onnx::text::assets::resetUnitVerificationForTesting();
    nitro::onnx::text::assets::recordUnitFailure("dict-jieba", TextErrorCode::AssetExtractFailed, "disk full");
    check(nitro::onnx::text::assets::unitVerification("dict-jieba").state ==
              nitro::onnx::text::assets::UnitVerificationState::FailedRetryable,
          "extraction failure is retryable");
    nitro::onnx::text::assets::recordUnitVerified("dict-jieba");
    check(nitro::onnx::text::assets::unitVerification("dict-jieba").state ==
              nitro::onnx::text::assets::UnitVerificationState::Verified,
          "a retryable failure heals on success");

    nitro::onnx::text::assets::recordUnitFailure("dict-jieba", TextErrorCode::AssetIntegrityMismatch, "hash");
    nitro::onnx::text::assets::recordUnitVerified("dict-jieba");
    check(nitro::onnx::text::assets::unitVerification("dict-jieba").state ==
              nitro::onnx::text::assets::UnitVerificationState::FailedPermanent,
          "a permanent failure does not heal");
    check(nitro::onnx::text::assets::unitVerification("dict-jieba").failure.code == "ASSET_INTEGRITY_MISMATCH",
          "the permanent failure keeps its code");
  }
}

void testShippedDimensionWithNoBundle() {
  BundledAssets::resetForTesting();
  nitro::onnx::text::assets::resetUnitVerificationForTesting();
  const std::vector<ComponentCapability> report = describeCapabilities();

  // keyword/zh stopped being pending when the Chinese stopword table shipped. The
  // row now declares a real dimension whose unit this build cannot see, which is
  // the second shape the aggregate has to get right: "the capability is in the
  // build, this install carries no data for it" must read as disabled-with-a-
  // reason, not as a missing gap and not as live.
  const LanguageCapability* keywordZh = languageOf(report, "keyword", "zh");
  check(keywordZh != nullptr, "keyword/zh is declared");
  if (keywordZh != nullptr) {
    check(keywordZh->pending.empty(), "keyword/zh has no gap left");
    check(keywordZh->dimensions.size() == 1, "keyword/zh declares exactly one dimension");
    const UnitCapability* table = unitOf(*keywordZh, "dict-zh-stopwords");
    check(table != nullptr, "the stopword unit is still visible as an asset");
    check(table != nullptr && table->availability == BuildAvailability::Disabled,
          "a build with no bundle reports it disabled");
    check(!keywordZh->full(), "keyword/zh is partial without a bundle");
  }

  // spell/zh no longer has a gap: the lexicon (dict-jieba, reused as the word
  // list and the frequency table), the confusion set and the pinyin table all
  // ship. A build with no bundle sees three disabled units and a partial row, not
  // a pending one - "this install carries no data" and "the feature does not
  // exist" stay distinguishable.
  const LanguageCapability* spellZh = languageOf(report, "spell", "zh");
  check(spellZh != nullptr, "spell/zh is declared");
  if (spellZh != nullptr) {
    check(spellZh->pending.empty(), "spell/zh has no declared gap");
    check(spellZh->dimensions.size() == 2, "spell/zh declares check and suggest");
    for (const char* unitName : {"dict-jieba", "dict-zh-confusion", "dict-zh-pinyin"}) {
      const UnitCapability* unit = unitOf(*spellZh, unitName);
      check(unit != nullptr && unit->availability == BuildAvailability::Disabled,
            std::string("no bundle disables ") + unitName);
    }
    check(!spellZh->full(), "spell/zh is partial without a bundle");
  }

  const LanguageCapability* lidMul = languageOf(report, "lid", "mul");
  check(lidMul != nullptr, "lid/mul is declared");
  if (lidMul != nullptr) {
    check(lidMul->assets.empty(), "a host-supplied gap names no unit");
    check(lidMul->pending.size() == 1 && lidMul->pending[0].kind == "host-supplied",
          "the lid gap keeps its kind");
  }
  // rewrite has the same host-supplied shape as lid, and the same trap: "no
  // weights are packaged" must not turn into "the capability is absent". What a
  // caller can rely on is that rewrite() exists and will throw NOT_LOADED until
  // load() succeeds, which is why this row is partial rather than missing.
  const LanguageCapability* rewriteEn = languageOf(report, "rewrite", "en");
  check(rewriteEn != nullptr, "rewrite/en is declared");
  if (rewriteEn != nullptr) {
    check(rewriteEn->assets.empty(), "rewrite names no asset unit");
    check(rewriteEn->dimensions.empty(), "a host-supplied dimension is not reported as live");
    check(rewriteEn->pending.size() == 1 && rewriteEn->pending[0].dimension == "rewrite" &&
              rewriteEn->pending[0].kind == "host-supplied",
          "rewrite reports its gap as host-supplied");
    check(!rewriteEn->full(), "rewrite/en stays partial until a caller loads a model");
  }
}

// The feature lists answer "which grammatical features take part in a path that
// works", not "which combinations are accepted". Two things must hold: a live
// dimension's features are listed, and a pending dimension's are not - otherwise
// the field would be advertising the very capability the row just called
// not-implemented.
void testMorphFeatures() {
  BundledAssets::resetForTesting();
  nitro::onnx::text::assets::resetUnitVerificationForTesting();
  const std::vector<ComponentCapability> report = describeCapabilities();

  const LanguageCapability* inflectorEn = languageOf(report, "inflector", "en");
  check(inflectorEn != nullptr, "inflector/en is declared");
  if (inflectorEn != nullptr) {
    const std::vector<std::string> expected{"Degree", "Number", "Person", "Tense", "VerbForm"};
    check(inflectorEn->analyzeFeatures == expected, "analyze lists the features it can report");
    check(inflectorEn->generateFeatures == expected, "generate lists the features its slots consume");
    check(inflectorEn->paradigmFeatures.empty(), "a pending paradigm() claims no features");
  }

  for (const char* code : {"es", "de", "ru"}) {
    const LanguageCapability* other = languageOf(report, "inflector", code);
    check(other != nullptr, "the pending language is declared");
    if (other != nullptr) {
      check(other->analyzeFeatures.empty() && other->generateFeatures.empty(),
            "a language with no working path lists no features");
    }
  }

  // Only the inflector has morphological features at all; the field must stay
  // empty elsewhere instead of picking up the one row that exists.
  for (const ComponentCapability& component : report) {
    if (component.component == "inflector") continue;
    for (const LanguageCapability& language : component.languages) {
      check(language.analyzeFeatures.empty() && language.generateFeatures.empty() &&
                language.paradigmFeatures.empty(),
            "no other component claims morphological features");
    }
  }
}

// `attributes` and `indexRevision` used to be structurally present and always
// empty, which is worse than absent: a caller reading a field that can only ever
// be null learns to skip the whole report. These two checks pin the fields to
// their data source so they cannot silently go back.
void testUnitAttributesAndIndexRevision() {
  const fs::path root = fs::temp_directory_path() / "nitro_capability_attributes";
  fs::remove_all(root);
  const std::string bytes = "NPD1\x00paradigm";
  writeFile(root / "dict/en/paradigm.bin", bytes);

  AssetUnit paradigm;
  paradigm.unit = "paradigm-en";
  paradigm.component = "inflector";
  paradigm.languages = {"en"};
  AssetFile file;
  file.path = "dict/en/paradigm.bin";
  file.bytes = bytes.size();
  file.sha256 = nitro::onnx::text::sha256Hex(bytes);
  // The licence ships with the unit and sorts before the table, so a revision
  // taken from `files.front()` would hash the licence and still look valid.
  AssetFile licence;
  licence.path = "dict/en/LICENSE-DATA";
  licence.bytes = 7;
  licence.sha256 = std::string(64, 'a');
  paradigm.files = {licence, file};
  paradigm.attributes = {{"paddingSide", "left"}, {"yoFolding", "false"}};

  BundledAssets::resetForTesting();
  nitro::onnx::text::assets::resetUnitVerificationForTesting();
  install(AssetManifest::fromUnits({paradigm}, kFakeDigest), root);

  const std::vector<ComponentCapability> report = describeCapabilities();
  const LanguageCapability* en = languageOf(report, "inflector", "en");
  check(en != nullptr, "inflector/en is declared");
  if (en != nullptr) {
    const UnitCapability* unit = unitOf(*en, "paradigm-en");
    check(unit != nullptr, "the packaged paradigm unit is listed");
    if (unit != nullptr) {
      const std::vector<std::string> expected{"paddingSide=left", "yoFolding=false"};
      check(unit->attributes == expected, "unit attributes are reported in manifest order");
    }
  }

  const auto componentOf = [](const std::vector<ComponentCapability>& entries,
                              const std::string& name) -> const ComponentCapability* {
    for (const ComponentCapability& entry : entries) {
      if (entry.component == name) return &entry;
    }
    return nullptr;
  };

  const ComponentCapability* inflector = componentOf(report, "inflector");
  check(inflector != nullptr && inflector->indexRevision.has_value(),
        "a component with a packaged index reports a revision");
  if (inflector != nullptr && inflector->indexRevision.has_value()) {
    // This manifest carries the table and no headword list, so the identity is the
    // table alone - the same shape load() produces on a host without a bundle.
    const std::string expected = nitro::onnx::text::deriveIndexRevision(
        "nfc-then-lower", std::string(nitro::onnx::text::kLemmaUnicodeVersion),
        nitro::onnx::text::kLowercaseMappingDigest,
        nitro::onnx::text::combineIndexDigests(file.sha256, ""));
    check(*inflector->indexRevision == expected, "the revision derives from the packaged bytes");
  }

  // No index table means no identity, and inventing one would let two different
  // builds claim the same index.
  const ComponentCapability* tokenizer = componentOf(report, "tokenizer");
  check(tokenizer != nullptr && !tokenizer->indexRevision.has_value(),
        "a component without an index stays null");

  BundledAssets::resetForTesting();
  nitro::onnx::text::assets::resetUnitVerificationForTesting();
  for (const ComponentCapability& component : describeCapabilities()) {
    check(!component.indexRevision.has_value(), "no bundle means no revision: " + component.component);
  }
  fs::remove_all(root);
}

}  // namespace

int main() {
  testAggregationGolden();
  testNoBundle();
  testVerifiedBundle();
  testFailureStates();
  testShippedDimensionWithNoBundle();
  testMorphFeatures();
  testUnitAttributesAndIndexRevision();

  std::printf("%d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}