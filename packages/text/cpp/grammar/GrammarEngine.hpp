#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "grammar/GrammarRules.hpp"

#include "nitro_onnx/core/execution_evidence.hpp"

namespace nitro::onnx::text {

class TextClassifierEngine;

struct GrammarSentenceOutcome {
  int32_t start = -1;
  int32_t end = -1;
  std::string label;
  float score = 0.0f;
  bool isProbability = false;
  std::vector<GrammarRuleSuggestion> suggestions;
};

struct GrammarOutcome {
  std::vector<GrammarSentenceOutcome> sentences;
  bool isProbability = false;
};

/**
 * §5.8: sentence split, then one classification per sentence. Sentences beyond
 * `maxBatchSize` run in sequential groups; one failed group fails the call
 * instead of returning a partial report.
 */
class GrammarEngine {
 public:
  static std::shared_ptr<GrammarEngine> create(std::shared_ptr<TextClassifierEngine> classifier,
                                              std::vector<std::string> id2label, size_t maxBatchSize);

  GrammarOutcome check(std::string_view utf8);

  // Node-level per-EP evidence; forwards the wrapped classifier session.
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

 private:
  GrammarEngine(std::shared_ptr<TextClassifierEngine> classifier, std::vector<std::string> id2label,
                size_t maxBatchSize);

  std::shared_ptr<TextClassifierEngine> classifier_;
  std::vector<std::string> id2label_;
  size_t maxBatchSize_ = 1;
};

}
