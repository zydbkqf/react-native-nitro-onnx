#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>

#include "HybridTextRerankerSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class TextRerankerEngine;
}  // namespace nitro::onnx::text

namespace margelo::nitro::onnx::text {

// Task 'rerank' (dev/P1-extend.md §5.11). One serialized session, one tokenizer
// handle; documents are chunked internally, so the object never answers
// BATCH_TOO_LARGE.
class NitroTextReranker final : public HybridTextRerankerSpec {
 public:
  NitroTextReranker();
  ~NitroTextReranker() override;

  std::shared_ptr<Promise<void>> load(const TextModelConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<RankedDocument>>> rerank(
      const std::string& query, const std::vector<std::string>& documents,
      const std::optional<RerankOptions>& options) override;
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

  std::shared_ptr<::nitro::onnx::text::TextRerankerEngine> engine_;
  bool isProbability_ = false;
};

}  // namespace margelo::nitro::onnx::text
