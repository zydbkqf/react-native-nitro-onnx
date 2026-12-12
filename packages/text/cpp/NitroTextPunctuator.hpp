#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include "HybridTextPunctuatorSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class JiebaSegmenter;
class PunctuationEngine;
}  // namespace nitro::onnx::text

namespace margelo::nitro::onnx::text {

// P1 §5.2. Punctuation restoration runs one chunk at a time through the jieba
// frontend; the object only owns state, admission and result conversion.
class NitroTextPunctuator final : public HybridTextPunctuatorSpec {
 public:
  NitroTextPunctuator();
  ~NitroTextPunctuator() override;

  std::shared_ptr<Promise<void>> load(const PunctuatorConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<PunctuationResult>> restore(const std::string& text) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  std::unique_ptr<::nitro::onnx::text::PunctuationEngine> engine_;
  std::unique_ptr<::nitro::onnx::text::JiebaSegmenter> jieba_;
};

}  // namespace margelo::nitro::onnx::text
