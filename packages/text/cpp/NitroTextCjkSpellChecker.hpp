#pragma once

#include <atomic>
#include <memory>
#include <mutex>

#include "HybridTextCjkSpellCheckerSpec.hpp"
#include "LoadState.hpp"

namespace nitro::onnx::text {
struct SpellLexicon;
struct SpellConfusion;
struct SpellPinyin;
class NgramScoringEngine;
class NgramTokenizer;
class JiebaSegmenter;
}

namespace margelo::nitro::onnx::text {

// P1 §5.7. `lexicon+ngram` adds the context term through callbacks into the
// n-gram engine; a build without NGRAM rejects that ranking instead of silently
// degrading to lexicon scores.
class NitroTextCjkSpellChecker final : public HybridTextCjkSpellCheckerSpec {
 public:
  NitroTextCjkSpellChecker();
  ~NitroTextCjkSpellChecker() override;

  std::shared_ptr<Promise<void>> load(const CjkSpellConfig& config) override;
  bool isLoaded() override;
  std::shared_ptr<Promise<std::vector<CjkSuggestion>>> check(
      const std::string& text, const std::optional<CjkCheckOptions>& options) override;
  std::shared_ptr<Promise<void>> unload() override;

 private:
  using State = ::nitro::onnx::text::LoadState;

  mutable std::mutex mutex_;
  State state_ = State::Idle;
  std::atomic<int> inFlight_{0};
  std::shared_ptr<::nitro::onnx::text::SpellLexicon> lexicon_;
  std::shared_ptr<::nitro::onnx::text::SpellConfusion> confusion_;
  std::shared_ptr<::nitro::onnx::text::SpellPinyin> pinyin_;
  size_t maxCandidates_ = 5;
  bool unknownCharacterCandidates_ = false;
  // `jieba_` is declared before `ngramTokenizer_` so it outlives the borrower.
  std::shared_ptr<::nitro::onnx::text::JiebaSegmenter> jieba_;
  std::shared_ptr<::nitro::onnx::text::NgramTokenizer> ngramTokenizer_;
  std::shared_ptr<::nitro::onnx::text::NgramScoringEngine> ngram_;
};

}  // namespace margelo::nitro::onnx::text
