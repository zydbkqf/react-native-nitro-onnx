#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "HybridTextPosSpec.hpp"

#include "model/TextModelEngines.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class TokenizerAdapter;
}

namespace margelo::nitro::onnx::text {

// Task 'pos' (design §8.6). Shares the token engine with NER; only the
// word-level packaging differs, because POS returns one tag per word.
class NitroTextPos final : public HybridTextPosSpec {
 public:
  NitroTextPos();
  ~NitroTextPos() override;

  std::shared_ptr<Promise<void>> load(const TextModelConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<std::vector<PosToken>>>> tag(const std::vector<std::string>& texts) override;
  std::shared_ptr<Promise<std::vector<std::vector<PosToken>>>> tagIds(const TokenIdBatch& batch) override;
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
  PosTagset tagset_ = PosTagset::UD;
};

}  // namespace margelo::nitro::onnx::text
