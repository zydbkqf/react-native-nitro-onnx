#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

#include "HybridTextReadabilityAnalyzerSpec.hpp"
#include "base/abbreviation_dictionary.hpp"
#include "jieba/jieba_adapter.hpp"
#include "lid/fasttext_lid_adapter.hpp"
#include "readability/syllables.hpp"
#include "LoadState.hpp"

namespace margelo::nitro::onnx::text {

// P1-E8. Owns the resources each declared mode needs; `analyze()` decides the
// `auto` branch per call and never mutates the config.
class NitroTextReadabilityAnalyzer final : public HybridTextReadabilityAnalyzerSpec {
 public:
  NitroTextReadabilityAnalyzer();
  ~NitroTextReadabilityAnalyzer() override;

  std::shared_ptr<Promise<void>> load(const ReadabilityConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<ReadabilityReport>> analyze(const std::string& text) override;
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
  ReadabilityLanguage language_ = ReadabilityLanguage::EN;
  bool useJieba_ = false;
  ::nitro::onnx::text::AbbreviationDictionary abbreviations_;
  ::nitro::onnx::text::SyllableCounter syllables_;
  std::unique_ptr<::nitro::onnx::text::JiebaSegmenter> jieba_;
  std::unique_ptr<::nitro::onnx::text::FasttextLidAdapter> lid_;
};

}  // namespace margelo::nitro::onnx::text
