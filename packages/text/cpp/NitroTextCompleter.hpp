#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include "HybridTextCompleterSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class TrieCompleter;
class NgramScoringEngine;
class NgramTokenizer;
class JiebaSegmenter;
}

namespace margelo::nitro::onnx::text {

// Owns the completion trie and, when `scorer: 'ngram'`, the scoring backend.
// Completion is an in-memory lookup with no model session, so there is no
// in-flight run counter of its own: state is swapped under the mutex and
// `complete()` copies its hits while holding the same lock.
class NitroTextCompleter final : public HybridTextCompleterSpec {
 public:
  NitroTextCompleter();
  ~NitroTextCompleter() override;

  std::shared_ptr<Promise<void>> load(const CompleterConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<CompletionCandidate>>> complete(
      const std::string& prefix, const std::optional<CompleteOptions>& options) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  // Throws TextException when a task method is called in the wrong state.
  void assertLoaded();

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::unique_ptr<::nitro::onnx::text::TrieCompleter> completer_;
  size_t maxCandidates_ = 10;
  size_t contextWindow_ = 0;
  bool ngramScorer_ = false;
  // `jieba_` must outlive `ngramTokenizer_`, which only borrows it.
  std::unique_ptr<::nitro::onnx::text::JiebaSegmenter> jieba_;
  std::unique_ptr<::nitro::onnx::text::NgramTokenizer> ngramTokenizer_;
  std::unique_ptr<::nitro::onnx::text::NgramScoringEngine> ngram_;
};

}  // namespace margelo::nitro::onnx::text
