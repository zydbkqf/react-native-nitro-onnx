#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include "HybridTextDependencyParserSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class DependencyParserEngine;
}

namespace margelo::nitro::onnx::text {

// §5.4: the object owns the session, the word-level tokenizer and the label
// table; `parse()` splits and batches sentences internally, so the caller never
// sees BATCH_TOO_LARGE.
class NitroTextDependencyParser final : public HybridTextDependencyParserSpec {
 public:
  NitroTextDependencyParser();
  ~NitroTextDependencyParser() override;

  std::shared_ptr<Promise<void>> load(const DependencyParserConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<std::vector<DependencyTree>>>> parse(
      const std::vector<std::string>& texts) override;
  std::shared_ptr<Promise<void>> unload() override;

  std::vector<ExecutionEvidence> executionEvidence() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  void assertLoaded();
  void assertLoadedUnderLock();
  void assertNoRunInFlight();

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};

  std::shared_ptr<::nitro::onnx::text::DependencyParserEngine> engine_;
};

}
