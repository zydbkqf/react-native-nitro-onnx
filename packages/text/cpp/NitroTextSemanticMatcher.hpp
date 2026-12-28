#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridTextSemanticMatcherSpec.hpp"

#include "model/MatchDecision.hpp"
#include "model/PairBudget.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class NliEngine;
}  // namespace nitro::onnx::text

namespace margelo::nitro::onnx::text {

// P2 §8.3: the semantic matcher. One session, one tokenizer, and a reference
// list that is replaced atomically - `match()` never observes a half-updated
// list, because a judgement against a mixed list is not reproducible.
class NitroTextSemanticMatcher final : public HybridTextSemanticMatcherSpec {
 public:
  NitroTextSemanticMatcher();
  ~NitroTextSemanticMatcher() override;

  std::shared_ptr<Promise<void>> load(const SemanticMatcherConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<void>> setReferences(const std::vector<std::string>& references) override;
  std::shared_ptr<Promise<SemanticMatchResult>> match(const std::string& answer) override;
  std::shared_ptr<Promise<void>> unload() override;

  std::vector<ExecutionEvidence> executionEvidence() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  void assertLoaded();
  void assertLoadedUnderLock();
  void assertNoRunInFlight();

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};

  std::shared_ptr<::nitro::onnx::text::NliEngine> engine_;
  std::vector<std::string> references_;
  ::nitro::onnx::text::model::MatchThresholds thresholds_;
  ::nitro::onnx::text::model::ThresholdSource thresholdSource_ =
      ::nitro::onnx::text::model::ThresholdSource::Builtin;
  ::nitro::onnx::text::model::PairTruncationPolicy policy_ =
      ::nitro::onnx::text::model::PairTruncationPolicy::TruncateAnswer;
  std::string nliArtifactDigest_;
  std::string tokenizerDigest_;
};

}  // namespace margelo::nitro::onnx::text