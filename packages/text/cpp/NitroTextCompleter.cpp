#include "NitroTextCompleter.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "NgramSupport.hpp"
#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "completion/trie_completer.hpp"
#include "ngram/NgramScoringEngine.hpp"
#include "ngram/NgramTokenizer.hpp"
#include "platform/ModelBytes.hpp"
#if NITRO_ONNX_TEXT_HAS_JIEBA
#include "jieba/jieba_adapter.hpp"
#endif

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::CompleterError;
using ::nitro::onnx::text::CompletionHit;
using ::nitro::onnx::text::JiebaSegmenter;
using ::nitro::onnx::text::NgramJiebaPaths;
using ::nitro::onnx::text::NgramScoringEngine;
using ::nitro::onnx::text::NgramStatus;
using ::nitro::onnx::text::NgramTokenizer;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::TrieCompleter;
using ::nitro::onnx::text::platform::readModelBytes;
using ::nitro::onnx::text::platform::resolveModelPath;

bool isPositiveInteger(double value) {
  return std::isfinite(value) && value >= 1 && value == static_cast<double>(static_cast<size_t>(value));
}

bool isNonNegativeInteger(double value) {
  return std::isfinite(value) && value >= 0 && value == static_cast<double>(static_cast<size_t>(value));
}

void throwIfNgramFailed(NgramStatus status, const std::string& detail) {
  if (status == NgramStatus::Ok) return;
  throw TextException(::nitro::onnx::text::ngramErrorCode(status), detail);
}

}  // namespace

NitroTextCompleter::NitroTextCompleter() : HybridObject(TAG) {}
NitroTextCompleter::~NitroTextCompleter() = default;

void NitroTextCompleter::assertLoaded() {
  if (state_ == State::Idle) {
    throw TextException(TextErrorCode::NotLoaded, "complete() needs a loaded dictionary");
  }
  if (state_ == State::Loading || state_ == State::Unloading) {
    throw TextException(TextErrorCode::UnloadInFlight, "the dictionary is being (un)loaded");
  }
}

std::shared_ptr<Promise<void>> NitroTextCompleter::load(const CompleterConfig& config) {
  size_t maxCandidates = 10;
  size_t contextWindow = 0;
  const bool wantsNgram = config.scorer.has_value() && config.scorer.value() == CompleterScorer::NGRAM;
  {
    std::unique_lock lock(mutex_);
    if (state_ == State::Loading) {
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    }
    if (state_ == State::Loaded) {
      throw TextException(TextErrorCode::AlreadyLoaded, "already loaded");
    }
    if (state_ == State::Unloading) {
      throw TextException(TextErrorCode::LoadInProgress, "an unload is still in progress");
    }
    if (config.maxCandidates.has_value()) {
      const double value = config.maxCandidates.value();
      if (!isPositiveInteger(value)) {
        throw TextException(TextErrorCode::ConfigInvalid, "maxCandidates must be a positive integer");
      }
      maxCandidates = static_cast<size_t>(value);
    }
    if (config.contextWindow.has_value()) {
      const double value = config.contextWindow.value();
      if (!isNonNegativeInteger(value)) {
        throw TextException(TextErrorCode::ConfigInvalid, "contextWindow must be a non-negative integer");
      }
      contextWindow = static_cast<size_t>(value);
    }

    if (wantsNgram) {
      if (!config.ngram.has_value()) {
        throw TextException(TextErrorCode::ConfigInvalid, "scorer 'ngram' requires an ngram config");
      }
      if (::nitro::onnx::text::isJiebaTokenization(config.ngram->tokenization) &&
          !config.jieba.has_value()) {
        throw TextException(TextErrorCode::ConfigInvalid,
                            "tokenization 'jieba-word' requires the jieba dictionary config");
      }
#ifndef NITRO_ONNX_TEXT_HAS_NGRAM
      throw TextException(TextErrorCode::FeatureUnavailable, "this build has no NGRAM component");
#endif
#if NITRO_ONNX_TEXT_HAS_JIEBA
#else
      if (::nitro::onnx::text::isJiebaTokenization(config.ngram->tokenization)) {
        throw TextException(TextErrorCode::FeatureUnavailable,
                            "tokenization 'jieba-word' needs a build with jieba");
      }
#endif
    } else if (config.ngram.has_value() || config.jieba.has_value()) {
      throw TextException(TextErrorCode::ConfigInvalid,
                          "ngram/jieba only apply to scorer 'ngram'; pass scorer: 'ngram'");
    }
    state_ = State::Loading;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextCompleter>(shared_from_this()),
                               dictionary = config.dictionary, ngramConfig = config.ngram,
                               jiebaConfig = config.jieba, wantsNgram, maxCandidates, contextWindow]() mutable {
    auto trie = std::make_unique<TrieCompleter>();
    std::unique_ptr<JiebaSegmenter> jieba;
    std::unique_ptr<NgramTokenizer> tokenizer;
    std::unique_ptr<NgramScoringEngine> engine;

    try {
      const std::string bytes = readModelBytes(dictionary);
      switch (trie->build(bytes)) {
        case CompleterError::None: break;
        case CompleterError::EmptyDictionary:
          throw TextException(TextErrorCode::ModelLoadFailed, "dictionary holds no usable entries");
        case CompleterError::InvalidLine:
          throw TextException(TextErrorCode::ModelLoadFailed, "dictionary line is not valid UTF-8 or has no word");
      }

      if (wantsNgram) {
        const std::string ngramBytes = readModelBytes(ngramConfig->model);
        NgramJiebaPaths jiebaPaths;
#if NITRO_ONNX_TEXT_HAS_JIEBA
        if (::nitro::onnx::text::isJiebaTokenization(ngramConfig->tokenization)) {
          jieba = std::make_unique<JiebaSegmenter>();
          jiebaPaths.dict = jiebaConfig.has_value() ? resolveModelPath(jiebaConfig->dict) : std::string();
          jiebaPaths.hmm = jiebaConfig.has_value() ? resolveModelPath(jiebaConfig->hmm) : std::string();
          if (jiebaConfig.has_value() && jiebaConfig->userDict.has_value()) {
            jiebaPaths.userDict = resolveModelPath(jiebaConfig->userDict.value());
          }
          ::nitro::onnx::text::JiebaResult result =
              jieba->load(jiebaPaths.dict, jiebaPaths.hmm, jiebaPaths.userDict);
          switch (result.status) {
            case ::nitro::onnx::text::JiebaStatus::Ok: break;
            case ::nitro::onnx::text::JiebaStatus::DictLoadFailed:
              throw TextException(TextErrorCode::ModelLoadFailed, "jieba dictionary is unreadable");
            case ::nitro::onnx::text::JiebaStatus::HmmLoadFailed:
              throw TextException(TextErrorCode::ModelLoadFailed, "jieba HMM model is unreadable");
            case ::nitro::onnx::text::JiebaStatus::UserDictLoadFailed:
              throw TextException(TextErrorCode::ModelLoadFailed, "jieba user dictionary is unreadable");
            default:
              throw TextException(TextErrorCode::ModelLoadFailed, "jieba initialisation failed");
          }
        }
#endif

        std::string error;
        NgramStatus status =
            NgramTokenizer::create(::nitro::onnx::text::toInternalTokenization(ngramConfig->tokenization),
                                   ::nitro::onnx::text::tokenizationLanguage(ngramConfig->tokenization),
                                   jieba.get(), jiebaPaths, tokenizer, &error);
        throwIfNgramFailed(status, error);
        status = NgramScoringEngine::create(ngramBytes, *tokenizer, engine, &error);
        throwIfNgramFailed(status, error);
      }
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    std::unique_lock lock(self->mutex_);
    self->completer_ = std::move(trie);
    self->jieba_ = std::move(jieba);
    self->ngramTokenizer_ = std::move(tokenizer);
    self->ngram_ = std::move(engine);
    self->ngramScorer_ = wantsNgram;
    self->maxCandidates_ = maxCandidates;
    self->contextWindow_ = contextWindow;
    self->state_ = State::Loaded;
  });
}

bool NitroTextCompleter::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<CompletionCandidate>>> NitroTextCompleter::complete(
    const std::string& prefix, const std::optional<CompleteOptions>& options) {
  size_t limit = 0;
  std::optional<std::string> context;
  {
    std::unique_lock lock(mutex_);
    assertLoaded();
    limit = maxCandidates_;
    if (options.has_value()) {
      if (options->limit.has_value()) {
        const double value = options->limit.value();
        if (!isNonNegativeInteger(value)) {
          throw TextException(TextErrorCode::InvalidInput, "limit must be a non-negative integer");
        }
        limit = static_cast<size_t>(value);
      }
      if (options->context.has_value()) {
        if (!ngramScorer_) {
          throw TextException(TextErrorCode::ConfigInvalid, "context only applies to scorer 'ngram'");
        }
        context = options->context;
      }
    }
  }

  return Promise<std::vector<CompletionCandidate>>::async(
      [self = std::dynamic_pointer_cast<NitroTextCompleter>(shared_from_this()), prefix, limit,
       context]() mutable {
        if (::nitro::onnx::text::validateUtf8(prefix) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "prefix is not well-formed UTF-8");
        }
        if (context.has_value() &&
            ::nitro::onnx::text::validateUtf8(*context) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "context is not well-formed UTF-8");
        }

        std::vector<CompletionCandidate> candidates;
        std::unique_lock lock(self->mutex_);
        self->assertLoaded();
        if (self->completer_ == nullptr || limit == 0) {
          return candidates;
        }

        std::vector<std::string> contextTokens;
        if (self->ngramScorer_ && context.has_value()) {
          std::string error;
          NgramStatus status = self->ngramTokenizer_->tokenize(*context, contextTokens, &error);
          throwIfNgramFailed(status, error);
          const size_t window = static_cast<size_t>(self->ngram_->order() - 1);
          if (contextTokens.size() > window) {
            contextTokens.erase(contextTokens.begin(),
                                contextTokens.end() - static_cast<std::ptrdiff_t>(window));
          }
          if (self->contextWindow_ > 0 && contextTokens.size() > self->contextWindow_) {
            contextTokens.erase(contextTokens.begin(),
                                contextTokens.end() - static_cast<std::ptrdiff_t>(self->contextWindow_));
          }
        }

        const std::vector<CompletionHit> hits = self->completer_->complete(prefix, limit);
        candidates.reserve(hits.size());
        for (const auto& hit : hits) {
          CompletionCandidate candidate;
          candidate.text = hit.text;
          candidate.score = hit.score;
          if (self->ngramScorer_) {
            std::vector<std::string> tokens;
            std::string error;
            NgramStatus status = self->ngramTokenizer_->tokenize(hit.text, tokens, &error);
            throwIfNgramFailed(status, error);
            if (!tokens.empty()) {
              candidate.lmScore = self->ngram_->scoreSequence(contextTokens, tokens);
            }
          }
          candidates.push_back(std::move(candidate));
        }

        if (self->ngramScorer_) {
          // Candidates the n-gram cannot tokenize keep their frequency order and
          // move behind the scored ones (§5.10).
          std::stable_sort(candidates.begin(), candidates.end(),
                           [](const CompletionCandidate& a, const CompletionCandidate& b) {
                             if (a.lmScore.has_value() != b.lmScore.has_value()) return a.lmScore.has_value();
                             if (a.lmScore.has_value() && *a.lmScore != *b.lmScore) {
                               return *a.lmScore > *b.lmScore;
                             }
                             if (a.score != b.score) return a.score > b.score;
                             return a.text < b.text;
                           });
        }
        return candidates;
      });
}

std::shared_ptr<Promise<void>> NitroTextCompleter::unload() {
  {
    std::unique_lock lock(mutex_);
    if (state_ == State::Idle) {
      return Promise<void>::async([]() {});
    }
    if (state_ == State::Loading) {
      throw TextException(TextErrorCode::UnloadInFlight, "a load is still in progress");
    }
    state_ = State::Unloading;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextCompleter>(shared_from_this())]() mutable {
    std::unique_lock lock(self->mutex_);
    self->completer_.reset();
    self->ngram_.reset();
    self->ngramTokenizer_.reset();
    self->jieba_.reset();
    self->ngramScorer_ = false;
    self->state_ = State::Idle;
  });
}

}  // namespace margelo::nitro::onnx::text
