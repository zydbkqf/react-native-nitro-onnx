#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "HybridTextSpellCheckerSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class HunspellAdapter;
}

namespace margelo::nitro::onnx::text {

// Holds the dictionary set. Lookups run in array order: the first dictionary
// that accepts a word ends the check, and suggestions are gathered from every
// dictionary then ranked once (design §6.3 / §8.7).
class NitroTextSpellChecker final : public HybridTextSpellCheckerSpec {
 public:
  NitroTextSpellChecker();
  ~NitroTextSpellChecker() override;

  std::shared_ptr<Promise<void>> load(const SpellCheckerConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<SpellCandidate>>> check(const std::string& text,
                                                             const std::optional<CheckOptions>& options) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  // Lock-taking hook for direct/unit-test callers; production run paths admit
  // through admitRun and re-check with assertLoadedUnderLock under mutex_.
  void assertLoaded();
  // Same check for a caller that already holds mutex_; std::mutex is not reentrant.
  void assertLoadedUnderLock();

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  std::vector<std::unique_ptr<::nitro::onnx::text::HunspellAdapter>> dictionaries_;
  size_t maxCandidates_ = 5;
};

}  // namespace margelo::nitro::onnx::text
