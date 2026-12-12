#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridTextTokenizerSpec.hpp"
#include "model/AdapterPtr.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class JiebaSegmenter;
class TokenizerAdapter;
}

namespace margelo::nitro::onnx::text {

// Owns the tokenizer engine and its lifecycle. Everything the JS side calls
// goes through a Promise, so the working thread never blocks the JS thread
// (design §10.4); the adapter itself is read-only once loaded, which is why
// concurrent encodes only need an in-flight count, not a second lock.
class NitroTextTokenizer final : public HybridTextTokenizerSpec {
 public:
  NitroTextTokenizer();
  ~NitroTextTokenizer() override;

  std::shared_ptr<Promise<void>> load(const TextTokenizerConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<EncodedBatch>> encode(const std::vector<std::string>& texts,
                                                const std::optional<EncodeOptions>& options) override;
  std::shared_ptr<Promise<std::vector<std::string>>> decode(const DecodeInput& batch,
                                                            const std::optional<DecodeOptions>& options) override;
  std::shared_ptr<Promise<std::vector<std::vector<PosToken>>>> segment(
      const std::vector<std::string>& texts, const std::optional<SegmentOptions>& options) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  // Unloading is set synchronously so a task that starts while the reset is
  // still queued cannot observe a half-torn-down tokenizer.
  using State = ::nitro::onnx::text::LoadState;

  // Throws TextException when a task method is called in the wrong state.
  void assertLoaded();
  // Throws TextException when another run is still in flight (design §10.4).
  void assertNoRunInFlight();

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};

  ::nitro::onnx::text::AdapterPtr adapter_;

  // `jieba()` is the only consumer of these; loading is deferred to the first
  // segment() call so an encoder-only app never pays the dictionary parse.
  std::optional<JiebaDictionary> jiebaConfig_;
  std::unique_ptr<::nitro::onnx::text::JiebaSegmenter> jieba_;

  bool addSpecialTokens_ = true;
  bool emitTypeIds_ = false;
  // 0 disables truncation; otherwise it is the token limit per sequence.
  size_t truncateLimit_ = 0;
  // Over-long batches are rejected instead of trimmed when `truncation: 'none'`.
  bool rejectOverlong_ = false;
  std::optional<int32_t> padTokenId_;
};


}  // namespace margelo::nitro::onnx::text
