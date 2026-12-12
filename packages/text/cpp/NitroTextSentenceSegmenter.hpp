#pragma once

#include <memory>
#include <mutex>
#include <string>

#include "HybridTextSentenceSegmenterSpec.hpp"
#include "base/abbreviation_dictionary.hpp"
#include "LoadState.hpp"

namespace margelo::nitro::onnx::text {

// P1-E7: exposes the abbreviation-aware sentence splitter. The dictionary is a
// value object, so a loaded segmenter owns a copy and runs need no in-flight
// counter beyond the state check.
class NitroTextSentenceSegmenter final : public HybridTextSentenceSegmenterSpec {
 public:
  NitroTextSentenceSegmenter();
  ~NitroTextSentenceSegmenter() override;

  std::shared_ptr<Promise<void>> load(const SentenceSegmenterConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<std::vector<SentenceSpan>>>> segment(
      const std::vector<std::string>& texts) override;
  std::vector<std::string> availableBuiltinLanguages() override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  void assertLoaded() const;

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  ::nitro::onnx::text::AbbreviationDictionary abbreviations_;
  std::string language_;
};

}  // namespace margelo::nitro::onnx::text
