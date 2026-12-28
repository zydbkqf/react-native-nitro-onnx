#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>

#include "HybridTextEncoderSpec.hpp"

#include "model/ModelContract.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class TextEncoderEngine;
class TokenizerAdapter;
}  // namespace nitro::onnx::text

namespace margelo::nitro::onnx::text {

// Owns one loaded embedding model. Promises and lifecycle live here; the
// session, tokenizer and contract live in the engine, so nothing about a run
// has to touch a Nitro type (design §6.5).
class NitroTextEncoder final : public HybridTextEncoderSpec {
 public:
  NitroTextEncoder();
  ~NitroTextEncoder() override;

  std::shared_ptr<Promise<void>> load(const TextModelConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<EmbeddingResult>> encode(const std::vector<std::string>& texts,
                                                   const std::optional<EncodeKindOptions>& options) override;
  std::shared_ptr<Promise<EmbeddingResult>> encodeIds(const TokenIdBatch& batch,
                                                      const std::optional<EncodeKindOptions>& options) override;
  std::shared_ptr<Promise<double>> similarity(const std::string& a, const std::string& b,
                                              const std::optional<SimilarityOptions>& options) override;
  std::vector<ExecutionEvidence> executionEvidence() override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  void assertLoaded();
  // Same check for a caller that already holds mutex_; std::mutex is not reentrant.
  void assertLoadedUnderLock();
  void assertNoRunInFlight();

  std::string prefixFor(const std::optional<TextPrefixKind>& kind) const;

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};

  std::shared_ptr<::nitro::onnx::text::TextEncoderEngine> engine_;
  // Prefix strings are read under the mutex; the engine takes them per call.
  std::string prefixDefault_;
  std::string prefixQuery_;
  std::string prefixPassage_;
};

}  // namespace margelo::nitro::onnx::text
