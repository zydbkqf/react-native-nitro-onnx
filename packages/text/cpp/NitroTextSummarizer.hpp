#pragma once

#include <atomic>
#include <mutex>

#include "HybridTextSummarizerSpec.hpp"

namespace margelo::nitro::onnx::text {

// Extractive summarizer (§8.5). No model and no tokenizer, so "load" only
// fixes the defaults; the work happens in TextRankEngine.
class NitroTextSummarizer final : public HybridTextSummarizerSpec {
 public:
  NitroTextSummarizer();
  ~NitroTextSummarizer() override;

  std::shared_ptr<Promise<void>> load(const SummarizerConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<SummaryResult>> summarize(const std::string& text,
                                                    const std::optional<SummaryOptions>& options) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  enum class State { Idle, Loaded };

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  size_t maxSentences_ = 3;
  size_t maxLength_ = 0;
};

}  // namespace margelo::nitro::onnx::text
