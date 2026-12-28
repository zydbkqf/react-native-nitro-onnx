#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include "HybridTextRewriterSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class RewriteProfile;
class Seq2SeqEngine;
class TokenizerAdapter;
}  // namespace nitro::onnx::text

namespace margelo::nitro::onnx::text {

// P2.3: one sentence in, one sentence out, through a seq2seq artifact. The
// engine and the tokenizer live together behind a shared_ptr so an unload()
// cannot tear them out from under a run that already reserved itself.
class NitroTextRewriter final : public HybridTextRewriterSpec {
 public:
  NitroTextRewriter();
  ~NitroTextRewriter() override;

  std::shared_ptr<Promise<void>> load(const RewriteConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<RewriteResult>> rewrite(const std::string& text) override;
  void cancel() override;
  std::shared_ptr<Promise<void>> unload() override;

  std::vector<ExecutionEvidence> executionEvidence() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  struct Session;

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  // Set by cancel(), cleared when a run is admitted, so a cancel that arrives
  // between two rewrites does not abort the next one.
  std::atomic<bool> cancelled_{false};
  std::shared_ptr<const Session> session_;
};

}  // namespace margelo::nitro::onnx::text