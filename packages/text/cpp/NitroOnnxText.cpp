#include "NitroOnnxText.hpp"

#include "NitroTextClassifier.hpp"
#include "NitroTextCompleter.hpp"
#include "NitroTextEncoder.hpp"
#include "NitroTextKeywordExtractor.hpp"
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

std::vector<TextComponent> NitroOnnxText::availableComponents() {
  // Static build info, synchronously readable (design §8.0.1). Tokenizers
  // appear only in builds that compiled the adapter (ONNX_TEXT_TOKENIZER);
  // completion and textrank are in-memory code and always present, and the
  // vendored fastText/Hunspell objects follow their build flags.
  // `runtime` means a linked ONNX Runtime; the two model tasks are compiled
  // whenever core is, and report themselves through `runtime`.
  std::vector<TextComponent> components{TextComponent::RUNTIME, TextComponent::COMPLETION,
                                        TextComponent::TEXTRANK};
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

}  // namespace margelo::nitro::onnx::text
