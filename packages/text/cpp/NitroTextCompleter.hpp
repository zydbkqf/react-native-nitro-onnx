#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include "HybridTextCompleterSpec.hpp"

namespace nitro::onnx::text {
class TrieCompleter;
}

namespace margelo::nitro::onnx::text {

// Owns the completion trie. Completion is an in-memory lookup with no model
// session, so there is no in-flight run counter of its own: the trie is swapped
// under the mutex and `complete()` copies its hits while holding the same lock
// (a lookup is short, unlike a tokenize pass).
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
  enum class State { Idle, Loading, Loaded, Unloading };

  // Throws TextException when a task method is called in the wrong state.
  void assertLoaded();

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::unique_ptr<::nitro::onnx::text::TrieCompleter> completer_;
  size_t maxCandidates_ = 10;
};

}  // namespace margelo::nitro::onnx::text
