#include "NitroOnnxText.hpp"

#include <optional>
#include <stdexcept>
#include <string>
#include <variant>

#include "capability/CapabilityReport.hpp"

#include "NitroTextClassifier.hpp"
#include "NitroTextCompleter.hpp"
#include "NitroTextDependencyParser.hpp"
#include "NitroTextGrammarChecker.hpp"
#include "NitroTextCjkSpellChecker.hpp"
#include "NitroTextEncoder.hpp"
#include "NitroTextKeywordExtractor.hpp"
#include "NitroTextInflector.hpp"
#include "NitroTextRewriter.hpp"
#include "NitroTextLemmatizer.hpp"
#include "NitroTextPunctuator.hpp"
#include "NitroTextReranker.hpp"
#include "NitroTextSemanticMatcher.hpp"
#include "NitroTextLanguageDetector.hpp"
#include "NitroTextNer.hpp"
#include "NitroTextPos.hpp"
#include "NitroTextReadabilityAnalyzer.hpp"
#include "NitroTextSentenceSegmenter.hpp"
#include "NitroTextSummarizer.hpp"
#include "NitroTextSpellChecker.hpp"
#include "NitroTextTokenizer.hpp"

#ifndef NITRO_ONNX_TEXT_HAS_JIEBA
#define NITRO_ONNX_TEXT_HAS_JIEBA 0
#endif
#ifndef NITRO_ONNX_TEXT_HAS_FASTTEXT
#define NITRO_ONNX_TEXT_HAS_FASTTEXT 0
#endif
#ifndef NITRO_ONNX_TEXT_HAS_HUNSPELL
#define NITRO_ONNX_TEXT_HAS_HUNSPELL 0
#endif

namespace margelo::nitro::onnx::text {

NitroOnnxText::NitroOnnxText() : HybridObject(TAG) {}

namespace {

namespace report = ::nitro::onnx::text::capability;

// The manifest names and the generated string unions list the same members, and
// check:capability-manifest rejects anything else, so an unknown name here is a
// build inconsistency rather than a caller error.
CapabilityComponent componentOf(const std::string& name) {
  if (name == "tokenizer") return CapabilityComponent::TOKENIZER;
  if (name == "segment") return CapabilityComponent::SEGMENT;
  if (name == "keyword") return CapabilityComponent::KEYWORD;
  if (name == "spell") return CapabilityComponent::SPELL;
  if (name == "lid") return CapabilityComponent::LID;
  if (name == "inflector") return CapabilityComponent::INFLECTOR;
  if (name == "rewrite") return CapabilityComponent::REWRITE;
  throw std::invalid_argument("unknown capability component: " + name);
}

CapabilityDimension dimensionOf(const std::string& name) {
  if (name == "tokenize") return CapabilityDimension::TOKENIZE;
  if (name == "segment") return CapabilityDimension::SEGMENT;
  if (name == "extract") return CapabilityDimension::EXTRACT;
  if (name == "check") return CapabilityDimension::CHECK;
  if (name == "suggest") return CapabilityDimension::SUGGEST;
  if (name == "detect") return CapabilityDimension::DETECT;
  if (name == "analyze") return CapabilityDimension::ANALYZE;
  if (name == "generate") return CapabilityDimension::GENERATE;
  if (name == "paradigm") return CapabilityDimension::PARADIGM;
  if (name == "rewrite") return CapabilityDimension::REWRITE;
  throw std::invalid_argument("unknown capability dimension: " + name);
}

BuildAvailability availabilityOf(report::BuildAvailability value) {
  return value == report::BuildAvailability::Disabled ? BuildAvailability::DISABLED : BuildAvailability::ENABLED;
}

AssetVerification verificationOf(report::Verification value) {
  switch (value) {
    case report::Verification::Verified:
      return AssetVerification::VERIFIED;
    case report::Verification::FailedPermanent:
      return AssetVerification::FAILED_PERMANENT;
    case report::Verification::FailedRetryable:
      return AssetVerification::FAILED_RETRYABLE;
    case report::Verification::Unverified:
      break;
  }
  return AssetVerification::UNVERIFIED;
}

using NullableFailure = std::optional<std::variant<nitro::NullType, VerificationFailure>>;

// `T | null` in the spec. The optional stays engaged and holds NullType for the
// empty case: an unengaged optional travels as `undefined`, and a caller testing
// `=== null` would then meet the wrong kind of absent.
NullableFailure nullableFailure(const std::optional<report::VerificationFailure>& failure) {
  if (!failure.has_value()) return NullableFailure(std::variant<nitro::NullType, VerificationFailure>(nitro::null));
  VerificationFailure generated;
  generated.code = failure->code;
  generated.assetUnit = failure->assetUnit;
  generated.message = failure->message;
  return NullableFailure(std::variant<nitro::NullType, VerificationFailure>(std::move(generated)));
}

}  // namespace


std::vector<TextComponent> NitroOnnxText::availableComponents() {
  // Static build info, synchronously readable (design §8.0.1). Tokenizers
  // appear only in builds that compiled the adapter (ONNX_TEXT_TOKENIZER);
  // completion and textrank are in-memory code and always present, and the
  // vendored fastText/Hunspell objects follow their build flags.
  // `runtime` means a linked ONNX Runtime; the two model tasks are compiled
  // whenever core is, and report themselves through `runtime`.
  std::vector<TextComponent> components{TextComponent::RUNTIME, TextComponent::COMPLETION,
                                        TextComponent::TEXTRANK, TextComponent::PUNCT};
#ifdef NITRO_ONNX_TEXT_HAS_NGRAM
  components.push_back(TextComponent::NGRAM);
#endif
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  components.push_back(TextComponent::TOKENIZERS);
#endif
#if NITRO_ONNX_TEXT_HAS_JIEBA
  components.push_back(TextComponent::JIEBA);
#endif
#if NITRO_ONNX_TEXT_HAS_FASTTEXT
  components.push_back(TextComponent::FASTTEXT);
#endif
#if NITRO_ONNX_TEXT_HAS_HUNSPELL
  components.push_back(TextComponent::HUNSPELL);
#endif
  return components;
}

std::vector<ComponentCapability> NitroOnnxText::capabilities() {
  // Straight projection of the capability report: the aggregation rules live in
  // cpp/capability/CapabilityReport.cpp and are driven by the same golden table
  // the JS checks use, so this method adds no second interpretation.
  std::vector<ComponentCapability> result;
  for (const auto& component : report::describeCapabilities()) {
    ComponentCapability entry;
    entry.component = componentOf(component.component);
    entry.status = component.full() ? ComponentStatus::FULL : ComponentStatus::PARTIAL;
    entry.indexRevision = component.indexRevision.has_value()
                              ? std::optional<std::variant<nitro::NullType, std::string>>(
                                    std::variant<nitro::NullType, std::string>(*component.indexRevision))
                              : std::optional<std::variant<nitro::NullType, std::string>>(
                                    std::variant<nitro::NullType, std::string>(nitro::null));
    for (const auto& language : component.languages) {
      LanguageCapability generatedLanguage;
      generatedLanguage.language = language.language;
      for (const auto& unit : language.assets) {
        UnitCapabilityState generatedUnit;
        generatedUnit.unit = unit.unit;
        for (const std::string& serves : unit.serves) generatedUnit.serves.push_back(dimensionOf(serves));
        generatedUnit.availability = availabilityOf(unit.availability);
        generatedUnit.verification = verificationOf(unit.verification);
        generatedUnit.verificationError = nullableFailure(unit.failure);
        generatedUnit.attributes = unit.attributes;
        generatedLanguage.assets.push_back(std::move(generatedUnit));
      }
      for (const auto& dimension : language.dimensions) {
        DimensionCapability generatedDimension;
        generatedDimension.dimension = dimensionOf(dimension.dimension);
        generatedDimension.availability = availabilityOf(dimension.availability);
        generatedDimension.verification = verificationOf(dimension.verification);
        generatedDimension.verificationError = nullableFailure(dimension.failure);
        generatedLanguage.dimensions.push_back(std::move(generatedDimension));
      }
      for (const auto& pending : language.pending) {
        PendingDimension generatedPending;
        generatedPending.dimension = dimensionOf(pending.dimension);
        generatedPending.kind = pending.kind;
        generatedPending.reason = pending.reason;
        generatedLanguage.pending.push_back(std::move(generatedPending));
      }
      generatedLanguage.analyzeFeatures = language.analyzeFeatures;
      generatedLanguage.generateFeatures = language.generateFeatures;
      generatedLanguage.paradigmFeatures = language.paradigmFeatures;
      entry.languages.push_back(std::move(generatedLanguage));
    }
    result.push_back(std::move(entry));
  }
  return result;
}

std::shared_ptr<HybridTextTokenizerSpec> NitroOnnxText::createTokenizer() {
  // Without the component the object still exists (autolinking constructs it)
  // but every call rejects, so a caller can probe it without a build branch.
  return std::make_shared<NitroTextTokenizer>();
}

std::shared_ptr<HybridTextEncoderSpec> NitroOnnxText::createEncoder() {
  return std::make_shared<NitroTextEncoder>();
}

std::shared_ptr<HybridTextClassifierSpec> NitroOnnxText::createClassifier() {
  return std::make_shared<NitroTextClassifier>();
}

std::shared_ptr<HybridTextNerSpec> NitroOnnxText::createNer() {
  return std::make_shared<NitroTextNer>();
}

std::shared_ptr<HybridTextPosSpec> NitroOnnxText::createPos() {
  return std::make_shared<NitroTextPos>();
}

std::shared_ptr<HybridTextSummarizerSpec> NitroOnnxText::createSummarizer() {
  return std::make_shared<NitroTextSummarizer>();
}

std::shared_ptr<HybridTextCompleterSpec> NitroOnnxText::createCompleter() {
  return std::make_shared<NitroTextCompleter>();
}

std::shared_ptr<HybridTextLanguageDetectorSpec> NitroOnnxText::createLanguageDetector() {
  return std::make_shared<NitroTextLanguageDetector>();
}

std::shared_ptr<HybridTextSpellCheckerSpec> NitroOnnxText::createSpellChecker() {
  return std::make_shared<NitroTextSpellChecker>();
}

std::shared_ptr<HybridTextSentenceSegmenterSpec> NitroOnnxText::createSentenceSegmenter() {
  return std::make_shared<NitroTextSentenceSegmenter>();
}

std::shared_ptr<HybridTextReadabilityAnalyzerSpec> NitroOnnxText::createReadabilityAnalyzer() {
  return std::make_shared<NitroTextReadabilityAnalyzer>();
}

std::shared_ptr<HybridTextKeywordExtractorSpec> NitroOnnxText::createKeywordExtractor() {
  return std::make_shared<NitroTextKeywordExtractor>();
}

std::shared_ptr<HybridTextPunctuatorSpec> NitroOnnxText::createPunctuator() {
  return std::make_shared<NitroTextPunctuator>();
}

std::shared_ptr<HybridTextRerankerSpec> NitroOnnxText::createReranker() {
  return std::make_shared<NitroTextReranker>();
}

std::shared_ptr<HybridTextSemanticMatcherSpec> NitroOnnxText::createSemanticMatcher() {
  return std::make_shared<NitroTextSemanticMatcher>();
}

std::shared_ptr<HybridTextDependencyParserSpec> NitroOnnxText::createDependencyParser() {
  return std::make_shared<NitroTextDependencyParser>();
}

std::shared_ptr<HybridTextGrammarCheckerSpec> NitroOnnxText::createGrammarChecker() {
  return std::make_shared<NitroTextGrammarChecker>();
}

std::shared_ptr<HybridTextLemmatizerSpec> NitroOnnxText::createLemmatizer() {
  return std::make_shared<NitroTextLemmatizer>();
}

std::shared_ptr<HybridTextInflectorSpec> NitroOnnxText::createInflector() {
  return std::make_shared<NitroTextInflector>();
}

std::shared_ptr<HybridTextRewriterSpec> NitroOnnxText::createRewriter() {
  return std::make_shared<NitroTextRewriter>();
}

std::shared_ptr<HybridTextCjkSpellCheckerSpec> NitroOnnxText::createCjkSpellChecker() {
  return std::make_shared<NitroTextCjkSpellChecker>();
}

}  // namespace margelo::nitro::onnx::text
