#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <variant>

#include "HybridTextInflectorSpec.hpp"
#include "InflectorLoadState.hpp"

namespace nitro::onnx::text::morph {
class MorphEngine;
}

namespace margelo::nitro::onnx::text {

// P2-gaps §9: analyze() reads text and returns readings per token; generate()
// takes one lemma and a feature set and returns forms. Different shapes on
// purpose - an inflector is not a lemmatizer with an extra flag, and a shared
// object would have to expose both token spans and forms to every caller.
class NitroTextInflector final : public HybridTextInflectorSpec {
 public:
  NitroTextInflector();
  ~NitroTextInflector() override;

  std::shared_ptr<Promise<void>> load(const InflectorConfig& config) override;
  bool isLoaded() override;
  std::variant<nitro::NullType, LexiconIndexInfo> indexInfo() override;
  std::shared_ptr<Promise<std::vector<MorphToken>>> analyze(const std::string& text) override;
  std::shared_ptr<Promise<std::vector<std::string>>> generate(const std::string& lemma,
                                                              const UdFeatures& features) override;
  std::shared_ptr<Promise<std::vector<ParadigmEntry>>> paradigm(const std::string& lemma) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  // The state machine lives in `InflectorLoadState.hpp`: `LoadClaim` is the only
  // writer of the Loading->Idle rollback, and it is tested without NitroModules.
  using State = ::nitro::onnx::text::InflectorLoadState;

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  // shared_ptr, not a plain member: analyze() copies it under the lock and keeps
  // the table alive for the whole call, so a concurrent unload() cannot pull it
  // out from under a running query.
  std::shared_ptr<const ::nitro::onnx::text::morph::MorphEngine> engine_;
  LexiconIndexInfo index_;
};

}  // namespace margelo::nitro::onnx::text