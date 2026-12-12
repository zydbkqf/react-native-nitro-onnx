#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <variant>

#include "HybridTextLemmatizerSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
class LemmaDictionary;
}

namespace margelo::nitro::onnx::text {

// P1 §5.3: word splitting and the lemma chain are pure CPU work; the object
// only owns the dictionary and the lifecycle. `language` is checked at load so
// no run-time language guess can turn this into a stemmer for other scripts.
class NitroTextLemmatizer final : public HybridTextLemmatizerSpec {
 public:
  NitroTextLemmatizer();
  ~NitroTextLemmatizer() override;

  std::shared_ptr<Promise<void>> load(const LemmatizerConfig& config) override;
  bool isLoaded() override;
  std::variant<nitro::NullType, LexiconIndexInfo> indexInfo() override;
  std::shared_ptr<Promise<std::vector<LemmaToken>>> lemmatize(const std::string& text) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  std::shared_ptr<::nitro::onnx::text::LemmaDictionary> dictionary_;
};

}  // namespace margelo::nitro::onnx::text
