#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "HybridTextLanguageDetectorSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class FasttextLidAdapter;
}

namespace margelo::nitro::onnx::text {

// Owns one fastText classifier. Detection is a single forward pass over an
// in-memory model.
//
// Two entry points, deliberately different units: `detect()` classifies a whole
// document, `detectSentences()` classifies spans the caller got from
// `TextSentenceSegmenter`. This object never segments text itself — doing so
// would make it depend on the tokenizer layer, which the P0 DAG forbids
// (P2-gaps §7.1).
class NitroTextLanguageDetector final : public HybridTextLanguageDetectorSpec {
 public:
  NitroTextLanguageDetector();
  ~NitroTextLanguageDetector() override;

  std::shared_ptr<Promise<void>> load(const LanguageDetectorConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<LanguageDetectionResponse>> detect(const std::string& text,
                                                             const std::optional<DetectOptions>& options) override;
  std::shared_ptr<Promise<SentenceLanguageResult>> detectSentences(
      const std::string& text, const std::vector<SentenceSpan>& segments,
      const std::optional<SentenceDetectOptions>& options) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  /** Extended grapheme clusters; below this a sentence gets no model run (§7.2). */
  static constexpr size_t kDefaultMinLength = 10;

  // Lock-taking hook for direct/unit-test callers; production run paths admit
  // through admitRun and re-check with assertLoadedUnderLock under mutex_.
  void assertLoaded();
  // Same check for a caller that already holds mutex_; std::mutex is not reentrant.
  void assertLoadedUnderLock();

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  std::unique_ptr<::nitro::onnx::text::FasttextLidAdapter> detector_;
  size_t minLength_ = kDefaultMinLength;
  /** SHA-256 of the loaded model bytes; part of every sentence-level envelope. */
  std::string modelDigest_;
};

}  // namespace margelo::nitro::onnx::text