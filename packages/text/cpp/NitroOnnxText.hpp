#pragma once

#include <vector>

#include "HybridOnnxTextSpec.hpp"

namespace margelo::nitro::onnx::text {

// The synchronous factory (design §3.2). Creating an object never throws: a
// missing native component surfaces as FEATURE_UNAVAILABLE from `load()`, so
// callers never have to null-check what the factory returns.
class NitroOnnxText final : public HybridOnnxTextSpec {
 public:
  NitroOnnxText();

  std::vector<TextComponent> availableComponents() override;
  std::shared_ptr<HybridTextTokenizerSpec> createTokenizer() override;
  std::shared_ptr<HybridTextEncoderSpec> createEncoder() override;
  std::shared_ptr<HybridTextClassifierSpec> createClassifier() override;
  std::shared_ptr<HybridTextNerSpec> createNer() override;
  std::shared_ptr<HybridTextPosSpec> createPos() override;
  std::shared_ptr<HybridTextSummarizerSpec> createSummarizer() override;
  std::shared_ptr<HybridTextCompleterSpec> createCompleter() override;
  std::shared_ptr<HybridTextLanguageDetectorSpec> createLanguageDetector() override;
  std::shared_ptr<HybridTextSpellCheckerSpec> createSpellChecker() override;
  std::shared_ptr<HybridTextSentenceSegmenterSpec> createSentenceSegmenter() override;
  std::shared_ptr<HybridTextReadabilityAnalyzerSpec> createReadabilityAnalyzer() override;
  std::shared_ptr<HybridTextKeywordExtractorSpec> createKeywordExtractor() override;
};

}  // namespace margelo::nitro::onnx::text
