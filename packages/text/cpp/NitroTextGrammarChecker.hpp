#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include "HybridTextGrammarCheckerSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class GrammarEngine;
}

namespace margelo::nitro::onnx::text {

// P1 §5.8. The model supplies per-sentence label/score only; every span in
// `suggestions` comes from the deterministic rule set.
class NitroTextGrammarChecker final : public HybridTextGrammarCheckerSpec {
 public:
  NitroTextGrammarChecker();
  ~NitroTextGrammarChecker() override;

  std::shared_ptr<Promise<void>> load(const TextModelConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<GrammarReport>> check(const std::string& text) override;
  std::shared_ptr<Promise<void>> unload() override;

  std::vector<ExecutionEvidence> executionEvidence() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  std::shared_ptr<::nitro::onnx::text::GrammarEngine> engine_;
};

}  // namespace margelo::nitro::onnx::text
