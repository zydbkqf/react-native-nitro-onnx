#pragma once

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_set>

#include "HybridTextKeywordExtractorSpec.hpp"
#include "LoadState.hpp"

namespace margelo::nitro::onnx::text {

// P1 §5.5. The TEXTRANK check is per method, not in `load()`: the batch path is
// usable in builds without the component, and `topK == 0` short-circuits before
// the check.
class NitroTextKeywordExtractor final : public HybridTextKeywordExtractorSpec {
 public:
  NitroTextKeywordExtractor();
  ~NitroTextKeywordExtractor() override;

  std::shared_ptr<Promise<void>> load(const KeywordConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<Keyword>>> extract(const std::string& text) override;
  std::shared_ptr<Promise<std::vector<std::vector<Keyword>>>> extractMany(
      const std::vector<std::string>& documents) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  // Lock-taking hook for direct/unit-test callers; production run paths admit
  // through admitRun and re-check with assertLoadedUnderLock under mutex_.
  void assertLoaded() const;
  // Same check for a caller that already holds mutex_; std::mutex is not reentrant.
  void assertLoadedUnderLock() const;

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  size_t topK_ = 10;
  std::unordered_set<std::string> stopwords_;
  std::string language_;
};

}  // namespace margelo::nitro::onnx::text
