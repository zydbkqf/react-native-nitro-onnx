#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>

#include "HybridTextClassifierSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class TextClassifierEngine;
}  // namespace nitro::onnx::text

namespace margelo::nitro::onnx::text {

// Task 'classification'. One loaded model, one serialized session; the labels
// are produced per call so `topK` and `all` need no reload.
class NitroTextClassifier final : public HybridTextClassifierSpec {
 public:
  NitroTextClassifier();
  ~NitroTextClassifier() override;

  std::shared_ptr<Promise<void>> load(const TextModelConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<ClassificationResult>>> classify(
      const std::vector<std::string>& texts, const std::optional<ClassifyOptions>& options) override;
  std::shared_ptr<Promise<std::vector<ClassificationResult>>> classifyIds(
      const TokenIdBatch& batch, const std::optional<ClassifyOptions>& options) override;
  std::shared_ptr<Promise<void>> unload() override;

  std::vector<ExecutionEvidence> executionEvidence() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  void assertLoaded();
  // Same check for a caller that already holds mutex_; std::mutex is not reentrant.
  void assertLoadedUnderLock();
  void assertNoRunInFlight();

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};

  std::shared_ptr<::nitro::onnx::text::TextClassifierEngine> engine_;
  std::vector<std::string> id2label_;
};

}  // namespace margelo::nitro::onnx::text
