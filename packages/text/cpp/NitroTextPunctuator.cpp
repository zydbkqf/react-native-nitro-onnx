#include "NitroTextPunctuator.hpp"

#include <cmath>
#include <exception>
#include <limits>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "jieba/jieba_adapter.hpp"
#include "jieba/jieba_config.hpp"
#include "model/AdapterPtr.hpp"
#include "model/ConfigConversion.hpp"
#include "model/EnginePostProcess.hpp"
#include "model/ModelContract.hpp"
#include "model/SessionFactory.hpp"
#include "platform/ModelBytes.hpp"
#include "punctuation/PunctuationEngine.hpp"
#include "punctuation/PunctuationVocab.hpp"
#include "punctuation/PunctuationWordEngine.hpp"
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::Activation;
using ::nitro::onnx::text::AdapterPtr;
using ::nitro::onnx::text::JiebaSegmenter;
using ::nitro::onnx::text::ModelConfig;
using ::nitro::onnx::text::ModelContract;
using ::nitro::onnx::text::PunctuationEngine;
using ::nitro::onnx::text::PunctuationWordEngine;
using ::nitro::onnx::text::TaskKind;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
using ::nitro::onnx::text::TokenizerError;
#endif
using ::nitro::onnx::text::VocabStatus;

namespace spec = ::margelo::nitro::onnx::text;

struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

EvidenceState mapEvidenceState(::nitro_onnx::core::EpExecutionState state) {
  using S = ::nitro_onnx::core::EpExecutionState;
  switch (state) {
    case S::CpuOnly: return EvidenceState::CPU_ONLY;
    case S::EpOnly: return EvidenceState::EP_ONLY;
    case S::Mixed: return EvidenceState::MIXED;
    case S::Unsupported: return EvidenceState::UNSUPPORTED;
    case S::ExecutionFailed: return EvidenceState::EXECUTION_FAILED;
    case S::AssignmentNotVerified: return EvidenceState::OPERATOR_ASSIGNMENT_NOT_VERIFIED;
    case S::NotCollected: return EvidenceState::NOT_COLLECTED;
  }
  return EvidenceState::OPERATOR_ASSIGNMENT_NOT_VERIFIED;
}

bool isWhitespaceOnly(const std::string& text) {
  for (char c : text) {
    if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') return false;
  }
  return true;
}

// Legacy char-level variant: four labels, frozen by that variant's own export.
constexpr const char* kLegacyLabels[] = {"none", "comma", "period", "question"};

// WordPiece variant: the five contract labels are frozen in order; the raw
// checkpoint classes remap onto them through the config labelMap.
constexpr const char* kFrozenPunctLabels[] = {"none", "comma", "period", "question", "exclamation"};

::nitro::onnx::text::NerAggregation aggregationFromSpec(const std::optional<spec::NerAggregation>& aggregation) {
  if (!aggregation.has_value()) return ::nitro::onnx::text::NerAggregation::First;
  switch (aggregation.value()) {
    case spec::NerAggregation::SIMPLE: return ::nitro::onnx::text::NerAggregation::Simple;
    case spec::NerAggregation::MAX: return ::nitro::onnx::text::NerAggregation::Max;
    case spec::NerAggregation::FIRST: return ::nitro::onnx::text::NerAggregation::First;
  }
  return ::nitro::onnx::text::NerAggregation::First;
}

::nitro::onnx::text::TypeIdsMode typeIdsModeFromSpec(const std::optional<spec::TypeIdsMode>& mode) {
  if (!mode.has_value()) return ::nitro::onnx::text::TypeIdsMode::None;
  switch (mode.value()) {
    case spec::TypeIdsMode::ZEROS: return ::nitro::onnx::text::TypeIdsMode::Zeros;
    case spec::TypeIdsMode::AUTO: return ::nitro::onnx::text::TypeIdsMode::Auto;
    default: return ::nitro::onnx::text::TypeIdsMode::None;
  }
}

}  // namespace

NitroTextPunctuator::NitroTextPunctuator() : HybridObject(TAG) {}
NitroTextPunctuator::~NitroTextPunctuator() = default;

std::shared_ptr<Promise<void>> NitroTextPunctuator::load(const PunctuatorConfig& config) {
  LoadClaim claim(mutex_, state_);

  std::size_t maxChars = 480;
  if (config.maxChars.has_value()) {
    const double raw = config.maxChars.value();
    if (!std::isfinite(raw) || raw <= 0 || raw != std::floor(raw) || raw > 16777216.0) {
      throw TextException(TextErrorCode::ConfigInvalid, "maxChars must be a positive integer");
    }
    maxChars = static_cast<std::size_t>(raw);
  }
  if (config.inputs.inputIds.empty()) {
    throw TextException(TextErrorCode::ConfigInvalid, "inputs.inputIds is required");
  }
  if (config.outputs.logits.empty()) {
    throw TextException(TextErrorCode::ConfigInvalid, "outputs.logits is required");
  }

  const bool wordPiece = config.tokenizer.has_value();

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextPunctuator>(shared_from_this()),
                                    config, maxChars, wordPiece]() {
    std::unique_ptr<PunctuationEngine> engine;
    std::unique_ptr<JiebaSegmenter> jieba;
    std::shared_ptr<PunctuationWordEngine> wordEngine;
    try {
      if (wordPiece) {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
        const std::string tokenizerBytes =
            ::nitro::onnx::text::platform::readModelBytes(config.tokenizer.value().tokenizer);
        AdapterPtr adapter = ::nitro::onnx::text::TokenizerAdapter::fromJson(tokenizerBytes);
        if (adapter == nullptr) {
          throw TextException(TextErrorCode::ModelLoadFailed, "tokenizer.json could not be parsed");
        }

        ModelConfig native;
        native.task = TaskKind::Punctuation;
        native.executionProviders = ::nitro::onnx::text::epPreferencesFromSpec(
            config.executionProviders, config.provider, &native.excludedProviders);
        const auto threads = ::nitro::onnx::text::threadCountsFromSpec(
            config.intraOpThreads, config.interOpThreads);
        native.intraOpThreads = threads.first;
        native.interOpThreads = threads.second;
        native.profilingFilePrefix = config.profilingFilePrefix;
        native.inputIds = config.inputs.inputIds;
        native.attentionMask = config.inputs.attentionMask.value_or("");
        native.typeIds = config.inputs.typeIds.value_or("");
        native.logits = config.outputs.logits;
        native.activation = Activation::Softmax;
        native.typeIdsMode = typeIdsModeFromSpec(config.tokenizer.value().typeIds);

        for (const char* label : kFrozenPunctLabels) native.id2label.emplace_back(label);

        if (!config.labelMap.has_value() || config.labelMap.value().size() != 5) {
          throw TextException(TextErrorCode::ConfigInvalid, "labelMap must hold five raw-to-contract entries");
        }
        for (const double raw : config.labelMap.value()) {
          if (!std::isfinite(raw) || raw < 0.0 || raw > 4.0 || raw != std::trunc(raw)) {
            throw TextException(TextErrorCode::ConfigInvalid, "labelMap entries must be integers in 0..4");
          }
          native.punctLabelMap.push_back(static_cast<std::int32_t>(raw));
        }

        if (config.tokenizer.value().padding.tokenId.has_value()) {
          const double pad = config.tokenizer.value().padding.tokenId.value();
          if (!std::isfinite(pad) || pad < 0.0 || pad > static_cast<double>(std::numeric_limits<int32_t>::max()) ||
              pad != std::trunc(pad)) {
            throw TextException(TextErrorCode::ConfigInvalid, "padding.tokenId must be a non-negative integer");
          }
          native.hasPadToken = true;
          native.padTokenId = static_cast<std::int32_t>(pad);
        }

        native.maxSequenceLength = maxChars;
        native.dynamicBatch = true;
        native.dynamicSequence = true;
        native.maxBatchSize = 1;

        const auto loaded = ::nitro::onnx::text::loadTextModelSessionFromFile(config.model, native);
        const ModelContract contract = ::nitro::onnx::text::resolveContract(native, loaded.metadata);
        if (native.hasPadToken) {
          ::nitro::onnx::text::validatePaddingTokenId(native, adapter->vocabSize());
        }
        wordEngine = PunctuationWordEngine::create(loaded.session, std::move(adapter), std::move(contract),
                                                   std::move(native), aggregationFromSpec(config.aggregation));
#else
        throw TextException(TextErrorCode::UnsupportedTask,
                            "tokenizer component is not compiled in; the WordPiece punctuator needs it");
#endif
      } else {
        if (!config.vocab.has_value()) {
          throw TextException(TextErrorCode::ConfigInvalid, "vocab is required for the char-level variant");
        }
        // labelMap and aggregation belong to the WordPiece variant; a char-level
        // checkpoint has neither raw classes nor subwords to aggregate.
        if (config.labelMap.has_value()) {
          throw TextException(TextErrorCode::ConfigInvalid, "labelMap is only valid for the WordPiece variant");
        }
        if (config.aggregation.has_value()) {
          throw TextException(TextErrorCode::ConfigInvalid, "aggregation is only valid for the WordPiece variant");
        }

        // Read on the worker: a missing file has to surface as MODEL_LOAD_FAILED
        // on the promise, not as a bare exception crossing the JSI boundary.
        const std::string vocabBytes = ::nitro::onnx::text::platform::readModelBytes(config.vocab.value());
        const auto parsed = ::nitro::onnx::text::parsePunctuationVocab(vocabBytes);
        switch (parsed.status) {
          case VocabStatus::Ok:
            break;
          case VocabStatus::InvalidUtf8:
            throw TextException(TextErrorCode::ModelLoadFailed, "the vocabulary is not valid UTF-8");
          case VocabStatus::InvalidLine:
            throw TextException(TextErrorCode::ConfigInvalid, "the vocabulary has a malformed line");
          case VocabStatus::NonContiguousIds:
            throw TextException(TextErrorCode::ConfigInvalid, "vocabulary ids must be exactly 0..n-1");
          case VocabStatus::MultiCodePointToken:
            throw TextException(TextErrorCode::ConfigInvalid,
                                "a positional vocabulary token is not a single code point");
        }

        // config.jieba is optional: without it the packaged dict-jieba unit is the
        // default, and only a build with no bundle in it makes this fail.
        const ::nitro::onnx::text::JiebaLoadPaths jiebaPaths =
            ::nitro::onnx::text::resolveJiebaPaths(config.jieba, "TextPunctuator");
        jieba = std::make_unique<JiebaSegmenter>();
        const auto jiebaStatus = jieba->load(jiebaPaths.dict, jiebaPaths.hmm, jiebaPaths.userDict);
        if (jiebaStatus.status != ::nitro::onnx::text::JiebaStatus::Ok) {
          throw TextException(TextErrorCode::ModelLoadFailed, "jieba dictionaries could not be loaded");
        }

        ModelConfig native;
        native.task = TaskKind::Punctuation;
        native.executionProviders = ::nitro::onnx::text::epPreferencesFromSpec(
            config.executionProviders, config.provider, &native.excludedProviders);
        const auto threads = ::nitro::onnx::text::threadCountsFromSpec(
            config.intraOpThreads, config.interOpThreads);
        native.intraOpThreads = threads.first;
        native.interOpThreads = threads.second;
        native.profilingFilePrefix = config.profilingFilePrefix;
        native.inputIds = config.inputs.inputIds;
        native.attentionMask = config.inputs.attentionMask.value_or("");
        native.typeIds = config.inputs.typeIds.value_or("");
        native.logits = config.outputs.logits;
        native.activation = Activation::None;
        for (const char* label : kLegacyLabels) native.id2label.emplace_back(label);
        const auto loaded = ::nitro::onnx::text::loadTextModelSessionFromFile(config.model, native);
        engine = PunctuationEngine::create(std::move(loaded), std::move(native),
                                           std::move(parsed.vocab), maxChars);
      }

      std::unique_lock lock(self->mutex_);
      self->engine_ = std::move(engine);
      self->jieba_ = std::move(jieba);
      self->wordEngine_ = std::move(wordEngine);
      self->state_ = State::Loaded;
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->engine_.reset();
      self->jieba_.reset();
      self->wordEngine_.reset();
      self->state_ = State::Idle;
      throw;
    }
  });
  claim.release();
  return task;
}

bool NitroTextPunctuator::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<PunctuationResult>> NitroTextPunctuator::restore(const std::string& text) {
  return Promise<PunctuationResult>::async(
      [self = std::dynamic_pointer_cast<NitroTextPunctuator>(shared_from_this()), text]() {
        if (::nitro::onnx::text::validateUtf8(text) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        if (text.empty() || isWhitespaceOnly(text)) {
          throw TextException(TextErrorCode::EmptyText, "restore() needs some text");
        }

        ::nitro::onnx::text::admitRun(self->mutex_, self->state_, self->inFlight_);
        RunGuard guard{self->inFlight_};

        PunctuationEngine* engine = nullptr;
        JiebaSegmenter* jieba = nullptr;
        PunctuationWordEngine* wordEngine = nullptr;
        {
          std::unique_lock lock(self->mutex_);
          engine = self->engine_.get();
          jieba = self->jieba_.get();
          wordEngine = self->wordEngine_.get();
        }
        if (engine == nullptr && wordEngine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
        }

        ::nitro::onnx::text::PunctuationOutput output;
        if (wordEngine != nullptr) {
          output = wordEngine->restore(text);
        } else {
          if (jieba == nullptr) {
            throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
          }
          output = engine->restore(text, *jieba);
        }

        PunctuationResult result;
        result.text = output.text;
        result.edits.reserve(output.edits.size());
        for (const auto& edit : output.edits) {
          result.edits.push_back(PunctuationEdit{static_cast<double>(edit.position), edit.text, edit.label});
        }
        return result;
      });
}

std::shared_ptr<Promise<void>> NitroTextPunctuator::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextPunctuator>(shared_from_this())]() {
    {
      std::unique_lock lock(self->mutex_);
      self->engine_.reset();
      self->jieba_.reset();
      self->wordEngine_.reset();
    }
    ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
  });
  claim.release();
  return task;
}

std::vector<ExecutionEvidence> NitroTextPunctuator::executionEvidence() {
  std::unique_lock lock(mutex_);
  if (state_ != State::Loaded || engine_ == nullptr) {
    return {};
  }
  ::nitro::onnx::text::assertNoRunInFlight(inFlight_);
  const auto evidence = engine_->executionEvidence();
  std::vector<ExecutionEvidence> result;
  result.reserve(evidence.size());
  for (const auto& item : evidence) {
    result.emplace_back(item.provider, mapEvidenceState(item.state),
                        static_cast<double>(item.totalNodes),
                        static_cast<double>(item.attributedNodes), item.reason);
  }
  return result;
}

}  // namespace margelo::nitro::onnx::text
