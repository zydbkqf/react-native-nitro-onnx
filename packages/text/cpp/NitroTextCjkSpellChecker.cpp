#include "NitroTextCjkSpellChecker.hpp"

#include <cmath>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "NgramSupport.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "assets/bundled_assets.hpp"
#include "base/utf8_offset.hpp"
#include "platform/ModelBytes.hpp"
#include "ngram/NgramScoringEngine.hpp"
#include "ngram/NgramTokenizer.hpp"
#include "platform/ModelBytes.hpp"
#include "spell/CjkSpellEngine.hpp"
#if NITRO_ONNX_TEXT_HAS_JIEBA
#include "jieba/jieba_adapter.hpp"
#endif

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::CjkSpellSuggestion;
using ::nitro::onnx::text::OffsetMapStatus;
using ::nitro::onnx::text::SpellConfusion;
using ::nitro::onnx::text::SpellDatasetStatus;
using ::nitro::onnx::text::SpellErrorType;
using ::nitro::onnx::text::SpellLexicon;
using ::nitro::onnx::text::SpellPinyin;
using ::nitro::onnx::text::SpellStatus;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::NgramStatus;
using ::nitro::onnx::text::SpellNgramScorer;
using ::nitro::onnx::text::platform::readModelBytes;
using ::nitro::onnx::text::platform::resolveModelPath;

// §5.7: maxCandidates is a count, 0 is the explicit short-circuit, and the
// override never takes the smaller value.
size_t resolveMaxCandidates(const std::optional<double>& value, TextErrorCode onInvalid) {
  if (!value.has_value()) return 5;
  const double raw = value.value();
  if (!std::isfinite(raw) || raw < 0 || raw != std::floor(raw) || raw > 9007199254740991.0) {
    throw TextException(onInvalid, "maxCandidates must be a non-negative integer");
  }
  return static_cast<size_t>(raw);
}

void throwDatasetFailure(SpellDatasetStatus status, const char* what) {
  switch (status) {
    case SpellDatasetStatus::Ok:
      return;
    case SpellDatasetStatus::InvalidUtf8:
      throw TextException(TextErrorCode::ModelLoadFailed,
                          std::string(what) + " is not valid UTF-8");
    case SpellDatasetStatus::InvalidLine:
      throw TextException(TextErrorCode::ModelLoadFailed,
                          std::string(what) + " has a malformed line");
    case SpellDatasetStatus::DuplicateEntry:
      throw TextException(TextErrorCode::ModelLoadFailed,
                          std::string(what) + " repeats an entry");
  }
}

// One packaged Chinese table. `declares()` separates "this build ships nothing"
// (the caller must pass a path) from "the manifest promised the file and it is
// unusable" (a packaging bug, which resolve() turns into AssetNotFound or
// AssetIntegrityMismatch instead of degrading to an empty checker).
std::string readBundledZhTable(std::string_view logicalPath, const char* what) {
  using ::nitro::onnx::text::assets::BundledAssets;
  if (!BundledAssets::declares(logicalPath)) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        std::string("no bundled ") + what + "; pass it in CjkSpellConfig");
  }
  ModelPath absolute;
  absolute.path = BundledAssets::resolve(std::string(logicalPath));
  absolute.base = ModelPathBase::ABSOLUTE;
  return readModelBytes(absolute);
}

::margelo::nitro::onnx::text::CjkErrorType toSpecType(SpellErrorType type) {
  switch (type) {
    case SpellErrorType::Homophone:
      return ::margelo::nitro::onnx::text::CjkErrorType::HOMOPHONE;
    case SpellErrorType::Shape:
      return ::margelo::nitro::onnx::text::CjkErrorType::SHAPE;
    case SpellErrorType::Word:
      return ::margelo::nitro::onnx::text::CjkErrorType::WORD;
  }
  return ::margelo::nitro::onnx::text::CjkErrorType::WORD;
}

}  // namespace

NitroTextCjkSpellChecker::NitroTextCjkSpellChecker() : HybridObject(TAG) {}
NitroTextCjkSpellChecker::~NitroTextCjkSpellChecker() = default;

std::shared_ptr<Promise<void>> NitroTextCjkSpellChecker::load(const CjkSpellConfig& config) {
  // The state check comes first: a load() on an already-loaded checker is
  // ALREADY_LOADED whatever paths it carries, and whatever language it names -
  // the arguments are only looked at by a call that could actually load. The
  // bytes are still resolved synchronously (before the async hop) so a bad
  // ModelPath stays a load-time error the caller sees immediately; the claim is
  // what puts the state back to Idle if a read or a check throws.
  LoadClaim claim(mutex_, state_);

  // §5.7: v1 is zh-Hans only; `zh-Hant` and other languages must not reuse the
  // same confusion set.
  if (config.language.has_value() && config.language.value() != "zh-Hans") {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "v1 only supports language 'zh-Hans'");
  }
  const bool wantsNgram = config.ranking == CjkSpellRanking::LEXICON_NGRAM;
  if (wantsNgram) {
    if (!config.ngram.has_value()) {
      throw TextException(TextErrorCode::ConfigInvalid,
                          "ranking 'lexicon+ngram' requires an ngram config");
    }
    if (::nitro::onnx::text::isJiebaTokenization(config.ngram->tokenization)) {
      throw TextException(TextErrorCode::ConfigInvalid,
                          "CjkSpellConfig has no jieba dictionary; use tokenization 'word:zh' or 'char'");
    }
#ifndef NITRO_ONNX_TEXT_HAS_NGRAM
    throw TextException(TextErrorCode::FeatureUnavailable,
                        "ranking 'lexicon+ngram' needs the NGRAM component, which this build lacks");
#endif
  } else if (config.ngram.has_value()) {
    throw TextException(TextErrorCode::ConfigInvalid, "ngram only applies to ranking 'lexicon+ngram'");
  }
  const size_t maxCandidates = resolveMaxCandidates(config.maxCandidates, TextErrorCode::ConfigInvalid);

  // Candidate sources, in the order the caller's words beat the package: an
  // explicit path always wins, an omitted one means "whatever this build ships".
  // Both Chinese tables are packaged (dict-zh-confusion, dict-zh-pinyin), and so
  // is the lexicon - jieba's dictionary, which already carries `word freq tag`,
  // so the word list and the frequency ranking come from one file instead of a
  // second 3 MB copy. A desktop build with no bundle still requires paths.
  std::string lexiconBytes;
  if (config.lexicon.has_value()) {
    lexiconBytes = readModelBytes(config.lexicon.value());
  } else {
    lexiconBytes = readBundledZhTable(::nitro::onnx::text::assets::kBundledZhLexiconPath, "zh lexicon");
  }

  bool hasConfusion = false;
  std::string confusionBytes;
  if (config.confusion.has_value()) {
    confusionBytes = readModelBytes(config.confusion.value());
    hasConfusion = true;
  } else if (::nitro::onnx::text::assets::BundledAssets::declares(
                 ::nitro::onnx::text::assets::kBundledZhConfusionPath)) {
    confusionBytes = readBundledZhTable(::nitro::onnx::text::assets::kBundledZhConfusionPath,
                                        "zh confusion set");
    hasConfusion = true;
  }

  bool hasPinyin = false;
  std::string pinyinBytes;
  if (config.pinyin.has_value()) {
    pinyinBytes = readModelBytes(config.pinyin.value());
    hasPinyin = true;
  } else if (::nitro::onnx::text::assets::BundledAssets::declares(
                 ::nitro::onnx::text::assets::kBundledZhPinyinPath)) {
    pinyinBytes = readBundledZhTable(::nitro::onnx::text::assets::kBundledZhPinyinPath,
                                     "zh pinyin table");
    hasPinyin = true;
  }

  // Both candidate sources are optional individually and together they are not:
  // with neither a confusion set nor a pinyin table there is nothing to propose,
  // and the checker would load happily and then always answer "no errors". The
  // packaged tables count as a source; only "the caller gave neither and the
  // build ships neither" is refused, and it is refused here rather than being
  // discovered by an empty result.
  if (!hasConfusion && !hasPinyin) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "CjkSpellConfig needs a confusion set, a pinyin table, or both");
  }

  std::string ngramBytes;
  if (wantsNgram) ngramBytes = readModelBytes(config.ngram->model);

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextCjkSpellChecker>(shared_from_this()),
      lexiconBytes = std::move(lexiconBytes), confusionBytes = std::move(confusionBytes),
      pinyinBytes = std::move(pinyinBytes), ngramBytes = std::move(ngramBytes), wantsNgram,
      tokenization = config.ngram.has_value() ? config.ngram->tokenization
                       : ::margelo::nitro::onnx::text::NgramTokenization::CHAR,
      maxCandidates,
      unknownCharacterCandidates = config.unknownCharacterCandidates.value_or(false)]() mutable {
        auto lexicon = std::make_shared<SpellLexicon>();
        auto confusion = std::make_shared<SpellConfusion>();
        std::shared_ptr<SpellPinyin> pinyin;
        std::shared_ptr<::nitro::onnx::text::NgramTokenizer> tokenizer;
        std::shared_ptr<::nitro::onnx::text::NgramScoringEngine> engine;
        try {
          throwDatasetFailure(lexicon->load(lexiconBytes), "lexicon");
          throwDatasetFailure(confusion->load(confusionBytes), "confusion set");
          if (!pinyinBytes.empty()) {
            pinyin = std::make_shared<SpellPinyin>();
            throwDatasetFailure(pinyin->load(pinyinBytes), "pinyin table");
          }
          if (wantsNgram) {
            std::unique_ptr<::nitro::onnx::text::NgramTokenizer> created;
            std::string error;
            NgramStatus status = ::nitro::onnx::text::NgramTokenizer::create(
                ::nitro::onnx::text::toInternalTokenization(tokenization),
                ::nitro::onnx::text::tokenizationLanguage(tokenization), nullptr,
                ::nitro::onnx::text::NgramJiebaPaths{}, created, &error);
            if (status != NgramStatus::Ok) {
              throw TextException(::nitro::onnx::text::ngramErrorCode(status), error);
            }
            tokenizer = std::move(created);
            std::unique_ptr<::nitro::onnx::text::NgramScoringEngine> scoring;
            status = ::nitro::onnx::text::NgramScoringEngine::create(ngramBytes, *tokenizer, scoring, &error);
            if (status != NgramStatus::Ok) {
              throw TextException(::nitro::onnx::text::ngramErrorCode(status), error);
            }
            engine = std::move(scoring);
          }
        } catch (...) {
          std::unique_lock lock(self->mutex_);
          self->state_ = State::Idle;
          throw;
        }

        std::unique_lock lock(self->mutex_);
        self->lexicon_ = std::move(lexicon);
        self->confusion_ = std::move(confusion);
        self->pinyin_ = std::move(pinyin);
        self->ngramTokenizer_ = std::move(tokenizer);
        self->ngram_ = std::move(engine);
        self->maxCandidates_ = maxCandidates;
        self->unknownCharacterCandidates_ = unknownCharacterCandidates;
        self->state_ = State::Loaded;
      });
  claim.release();
  return task;
}

bool NitroTextCjkSpellChecker::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<CjkSuggestion>>> NitroTextCjkSpellChecker::check(
    const std::string& text, const std::optional<CjkCheckOptions>& options) {
  // §5.7 + §3.13 ordering: options first, then the text, then admission.
  size_t overrideValue = 0;
  bool hasOverride = false;
  if (options.has_value() && options->maxCandidates.has_value()) {
    hasOverride = true;
    overrideValue = resolveMaxCandidates(options->maxCandidates, TextErrorCode::ConfigInvalid);
  }
  if (::nitro::onnx::text::validateUtf8(text) != OffsetMapStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }
  if (::nitro::onnx::text::isBlankText(text)) {
    throw TextException(TextErrorCode::EmptyText, "check() needs some text");
  }

  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};
  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<CjkSuggestion>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextCjkSpellChecker>(shared_from_this()), text,
             hasOverride, overrideValue]() {
        ::nitro::onnx::text::SyncRunGuard guard{self->inFlight_};

        std::shared_ptr<SpellLexicon> lexicon;
        std::shared_ptr<SpellConfusion> confusion;
        std::shared_ptr<SpellPinyin> pinyin;
        std::shared_ptr<::nitro::onnx::text::NgramTokenizer> tokenizer;
        std::shared_ptr<::nitro::onnx::text::NgramScoringEngine> ngram;
        size_t maxCandidates = 0;
        bool proposeUnknownCharacters = false;
        {
          std::unique_lock lock(self->mutex_);
          lexicon = self->lexicon_;
          confusion = self->confusion_;
          pinyin = self->pinyin_;
          tokenizer = self->ngramTokenizer_;
          ngram = self->ngram_;
          maxCandidates = self->maxCandidates_;
          proposeUnknownCharacters = self->unknownCharacterCandidates_;
        }
        if (lexicon == nullptr || confusion == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
        }
        const size_t effective = hasOverride ? overrideValue : maxCandidates;

        ::nitro::onnx::text::CjkSpellOptions spellOptions;
        spellOptions.unknownCharacterCandidates = proposeUnknownCharacters;

        SpellNgramScorer scorer;
        const SpellNgramScorer* scorerPtr = nullptr;
        // A tokenize failure must not degrade to an empty-context ranking:
        // capture it so the check fails loud instead of scoring silently.
        auto tokenizeStatus = std::make_shared<NgramStatus>(NgramStatus::Ok);
        auto tokenizeError = std::make_shared<std::string>();
        if (tokenizer != nullptr && ngram != nullptr) {
          scorer.tokenize = [tokenizer, tokenizeStatus, tokenizeError](std::string_view input) {
            std::vector<std::string> tokens;
            std::string error;
            if (tokenizer->tokenize(input, tokens, &error) != NgramStatus::Ok) {
                *tokenizeStatus = NgramStatus::InvalidInput;
                *tokenizeError = std::move(error);
                return std::vector<std::string>{};
            }
            return tokens;
          };
          scorer.score = [ngram](const std::vector<std::string>& history,
                                 const std::vector<std::string>& tokens) {
            return ngram->scoreSequence(history, tokens);
          };
          scorer.window = static_cast<size_t>(ngram->order() - 1);
          scorerPtr = &scorer;
        }

        const auto result = ::nitro::onnx::text::checkCjkSpell(
            *lexicon, *confusion, pinyin.get(), text, effective, scorerPtr, spellOptions);
        if (*tokenizeStatus != NgramStatus::Ok) {
          throw TextException(::nitro::onnx::text::ngramErrorCode(*tokenizeStatus),
                              "ngram tokenizer failed: " + *tokenizeError);
        }
        if (result.status == SpellStatus::InvalidUtf8) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        if (result.status == SpellStatus::EmptyText) {
          throw TextException(TextErrorCode::EmptyText, "check() needs some text");
        }

        std::vector<CjkSuggestion> suggestions;
        suggestions.reserve(result.suggestions.size());
        for (const CjkSpellSuggestion& suggestion : result.suggestions) {
          CjkSuggestion out;
          out.start = static_cast<double>(suggestion.start);
          out.end = static_cast<double>(suggestion.end);
          out.original = suggestion.original;
          out.errorType = toSpecType(suggestion.errorType);
          out.score = suggestion.score;
          out.candidates.reserve(suggestion.candidates.size());
          for (const auto& candidate : suggestion.candidates) {
            out.candidates.push_back(CjkSpellCandidate{candidate.text, candidate.score});
          }
          suggestions.push_back(std::move(out));
        }
        return suggestions;
      });
}

std::shared_ptr<Promise<void>> NitroTextCjkSpellChecker::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextCjkSpellChecker>(shared_from_this())]() {
        {
          std::unique_lock lock(self->mutex_);
          self->lexicon_.reset();
          self->confusion_.reset();
          self->pinyin_.reset();
          self->ngramTokenizer_.reset();
          self->ngram_.reset();
        }
        ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
      });
  claim.release();
  return task;
}

}  // namespace margelo::nitro::onnx::text
