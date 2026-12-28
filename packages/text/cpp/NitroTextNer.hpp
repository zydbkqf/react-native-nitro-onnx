#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "HybridTextNerSpec.hpp"

#include "model/TextModelEngines.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class TokenizerAdapter;
}

namespace margelo::nitro::onnx::text {

// Task 'ner' (design §8.4). Lifecycle and promises live here; decoding and
// inference stay in the engine so nothing about a run touches a Nitro type.
class NitroTextNer final : public HybridTextNerSpec {
 public:
  NitroTextNer();
  ~NitroTextNer() override;

  std::shared_ptr<Promise<void>> load(const TextModelConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<std::vector<EntityResult>>>> extractEntities(
      const std::vector<std::string>& texts, const std::optional<NerOptions>& options) override;
  std::shared_ptr<Promise<std::vector<std::vector<EntityResult>>>> extractEntitiesIds(
      const TokenIdBatch& batch, const std::optional<NerOptions>& options) override;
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
  std::shared_ptr<::nitro::onnx::text::TextTokenEngine> engine_;
  std::vector<std::string> labels_;
  ::nitro::onnx::text::NerLabelScheme scheme_ = ::nitro::onnx::text::NerLabelScheme::Bio;
};

}  // namespace margelo::nitro::onnx::text
