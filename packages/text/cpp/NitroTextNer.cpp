#include "NitroTextNer.hpp"
#include "LoadState.hpp"
#include "RunAdmission.hpp"

#include <algorithm>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "model/ConfigConversion.hpp"
#include "model/IdBatchConversion.hpp"
#include "model/ScalarConfig.hpp"
#include "model/SessionFactory.hpp"
#include "model/TokenDecoding.hpp"
#include "platform/ModelBytes.hpp"
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace margelo::nitro::onnx::text {

using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
using ::nitro::onnx::text::TokenizerError;
#endif

namespace {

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

::nitro::onnx::text::NerAggregation aggregationFromSpec(const std::optional<NerOptions>& options) {
  if (!options.has_value() || !options->aggregation.has_value()) return ::nitro::onnx::text::NerAggregation::First;
  switch (options->aggregation.value()) {
    case NerAggregation::SIMPLE: return ::nitro::onnx::text::NerAggregation::Simple;
    case NerAggregation::MAX: return ::nitro::onnx::text::NerAggregation::Max;
    case NerAggregation::FIRST: return ::nitro::onnx::text::NerAggregation::First;
  }
  return ::nitro::onnx::text::NerAggregation::First;
}

}  // namespace

NitroTextNer::NitroTextNer() : HybridObject(TAG) {}
NitroTextNer::~NitroTextNer() = default;

void NitroTextNer::assertLoaded() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextNer::assertLoadedUnderLock() {
  switch (state_) {
    case State::Loaded: return;
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    case State::Unloading:
      throw TextException(TextErrorCode::UnloadInFlight, "an unload is still in progress");
    case State::Idle:
      throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
  }
}

void NitroTextNer::assertNoRunInFlight() {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
}

std::shared_ptr<Promise<void>> NitroTextNer::load(const TextModelConfig& config) {
  LoadClaim claim(mutex_, state_);

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextNer>(shared_from_this()), config]() {
    std::shared_ptr<::nitro::onnx::text::TextTokenEngine> engine;
    // The engine owns the config from here on, so everything the object needs
    // later is copied out first.
    std::vector<std::string> labels;
    ::nitro::onnx::text::NerLabelScheme scheme = ::nitro::onnx::text::NerLabelScheme::Bio;
    try {
      // Parsing inside the try: a spec that fails to convert must not leave the
      // object stuck in Loading, where unload() would refuse to run.
      auto nativeConfig = ::nitro::onnx::text::modelConfigFromSpec(config);
      labels = nativeConfig.id2label;
      scheme = nativeConfig.labelScheme;
      // By path: no result from this object carries a weight digest, so nothing
      // has to be the buffer that was hashed; ONNX Runtime then resolves an
      // external-data shard next to the `.onnx` itself.
      const auto loaded = ::nitro::onnx::text::loadTextModelSessionFromFile(config.model, nativeConfig);
      const auto contract = ::nitro::onnx::text::resolveContract(nativeConfig, loaded.metadata);

      // Kept outside the guard: the engine constructor takes it in both builds.
      size_t limit = 0;
      ::nitro::onnx::text::AdapterPtr adapter;
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
      if (!config.tokenizer.has_value()) {
        throw TextException(TextErrorCode::ConfigInvalid, "tokenizer config is required in this build");
      }
      adapter = ::nitro::onnx::text::TokenizerAdapter::fromJson(
          ::nitro::onnx::text::platform::readModelBytes(config.tokenizer.value().tokenizer));
      if (adapter == nullptr) {
        throw TextException(TextErrorCode::ModelLoadFailed, "tokenizer.json could not be parsed");
      }

      const bool tokenizerTruncates =
          config.tokenizer.value().truncation.has_value() && config.tokenizer.value().truncation.value() == Truncation::LONGEST;
      if (tokenizerTruncates && config.tokenizer.value().maxTokenLength.has_value()) {
        limit = requireCount(config.tokenizer.value().maxTokenLength.value(), "maxTokenLength", false,
                             TextErrorCode::ConfigInvalid);
      }
      if (nativeConfig.truncate.value_or(false)) {
        limit = limit == 0 ? contract.sequenceLength : std::min(limit, contract.sequenceLength);
      }

#endif
      engine = ::nitro::onnx::text::TextTokenEngine::create(loaded.session, std::move(adapter), contract,
                                                           std::move(nativeConfig), limit);
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    {
      std::unique_lock lock(self->mutex_);
        self->engine_ = std::move(engine);
        self->labels_ = std::move(labels);
        self->scheme_ = scheme;
        self->state_ = State::Loaded;
      }
    });
  claim.release();
  return task;
  }

  bool NitroTextNer::isLoaded() {
    std::unique_lock lock(mutex_);
    return state_ == State::Loaded;
  }

  std::shared_ptr<Promise<std::vector<std::vector<EntityResult>>>> NitroTextNer::extractEntities(
      const std::vector<std::string>& texts, const std::optional<NerOptions>& options) {
    assertLoaded();

    // aggregationFromSpec can throw; keep it ahead of the reservation.
    const auto aggregation = aggregationFromSpec(options);
    assertNoRunInFlight();
    ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

    return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<std::vector<EntityResult>>>>(sync,
        [self = std::dynamic_pointer_cast<NitroTextNer>(shared_from_this()), texts, aggregation]() {
          RunGuard guard{self->inFlight_};
          std::shared_ptr<::nitro::onnx::text::TextTokenEngine> engine;
          std::vector<std::string> labels;
          ::nitro::onnx::text::NerLabelScheme scheme;
          {
            std::unique_lock lock(self->mutex_);
            self->assertLoadedUnderLock();
            engine = self->engine_;
            labels = self->labels_;
            scheme = self->scheme_;
          }
          if (engine == nullptr) {
            throw TextException(TextErrorCode::NotLoaded, "the extractor has no engine");
          }

          const auto predictions = engine->predict(texts, aggregation);
          std::vector<std::vector<EntityResult>> out;
          out.reserve(predictions.size());
          for (size_t row = 0; row < predictions.size(); ++row) {
            // The engine only knows class ids; resolving them is the object's job
            // because the label table lives with the config.
            std::vector<::nitro::onnx::text::WordPrediction> labelled = predictions[row];
            for (auto& word : labelled) {
              const size_t id = static_cast<size_t>(std::max<std::int32_t>(word.labelId, 0));
              word.label = id < labels.size() ? labels[id] : std::string();
            }
            const auto entities = ::nitro::onnx::text::decodeEntities(labelled, texts[row], scheme);
            std::vector<EntityResult> rowOut;
            rowOut.reserve(entities.size());
            for (const auto& entity : entities) {
              EntityResult result;
              result.label = entity.label;
              result.text = entity.text;
              result.start = static_cast<double>(entity.start);
              result.end = static_cast<double>(entity.end);
              result.score = static_cast<double>(entity.score);
              rowOut.push_back(std::move(result));
            }
            out.push_back(std::move(rowOut));
          }
          return out;
        });
  }


  std::shared_ptr<Promise<std::vector<std::vector<EntityResult>>>> NitroTextNer::extractEntitiesIds(
      const TokenIdBatch& batch, const std::optional<NerOptions>& options) {
  #ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
    throw TextException(TextErrorCode::UnsupportedTask,
                        "tokenizer is compiled in; use extractEntities(texts) instead of extractEntitiesIds()");
  #else
    assertLoaded();

    const auto ids = ::nitro::onnx::text::idRowsFromSpec(batch.ids);
    if (ids.empty() || ids.front().empty()) {
      throw TextException(TextErrorCode::InvalidInput, "ids must hold at least one non-empty row");
    }
    if (!batch.texts.has_value() || !batch.wordIds.has_value() || !batch.offsets.has_value()) {
      throw TextException(TextErrorCode::InvalidInput,
                          "extractEntitiesIds() needs texts, wordIds and offsets: entities are UTF-16 slices");
    }
    const size_t columns = ids.front().size();
    const auto texts = batch.texts.value();
    if (texts.size() != ids.size()) {
      throw TextException(TextErrorCode::InvalidInput, "texts and ids must have the same number of rows");
    }
    const auto wordIds = ::nitro::onnx::text::wordIdRowsFromSpec(batch.wordIds.value());
    if (wordIds.size() != ids.size()) {
      throw TextException(TextErrorCode::InvalidInput, "wordIds and ids must have the same number of rows");
    }
    for (size_t row = 0; row < ids.size(); ++row) {
      if (ids[row].size() != columns || wordIds[row].size() != columns) {
        throw TextException(TextErrorCode::InvalidInput, "ids and wordIds must be equally sized rectangles");
      }
    }
    std::optional<std::vector<std::vector<std::uint8_t>>> mask;
    if (batch.attentionMask.has_value()) {
      mask = ::nitro::onnx::text::maskRowsFromSpec(batch.attentionMask.value());
      if (mask->size() != ids.size()) {
        throw TextException(TextErrorCode::InvalidInput, "attentionMask and ids must have the same number of rows");
      }
      for (size_t row = 0; row < ids.size(); ++row) {
        if ((*mask)[row].size() != columns) {
          throw TextException(TextErrorCode::InvalidInput, "attentionMask and ids must be equally sized rectangles");
        }
      }
    }
    const auto offsets = ::nitro::onnx::text::offsetRowsFromBuffer(batch.offsets.value()->data(),
                                                                   batch.offsets.value()->size(), ids.size(), columns);

    const auto aggregation = aggregationFromSpec(options);
    assertNoRunInFlight();
    ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

    return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<std::vector<EntityResult>>>>(sync,
        [self = std::dynamic_pointer_cast<NitroTextNer>(shared_from_this()), ids, mask, wordIds, offsets, texts,
         aggregation]() {
          RunGuard guard{self->inFlight_};
          std::shared_ptr<::nitro::onnx::text::TextTokenEngine> engine;
          std::vector<std::string> labels;
          ::nitro::onnx::text::NerLabelScheme scheme;
          {
            std::unique_lock lock(self->mutex_);
            self->assertLoadedUnderLock();
            engine = self->engine_;
            labels = self->labels_;
            scheme = self->scheme_;
          }
          if (engine == nullptr) {
            throw TextException(TextErrorCode::NotLoaded, "the extractor has no engine");
          }

          const auto predictions = engine->predictFromIds(ids, mask.has_value() ? &mask.value() : nullptr, wordIds,
                                                          offsets, texts, aggregation);
          std::vector<std::vector<EntityResult>> out;
          out.reserve(predictions.size());
          for (size_t row = 0; row < predictions.size(); ++row) {
            std::vector<::nitro::onnx::text::WordPrediction> labelled = predictions[row];
            for (auto& word : labelled) {
              const size_t id = static_cast<size_t>(std::max<std::int32_t>(word.labelId, 0));
              word.label = id < labels.size() ? labels[id] : std::string();
            }
            const auto entities = ::nitro::onnx::text::decodeEntities(labelled, texts[row], scheme);
            std::vector<EntityResult> rowOut;
            rowOut.reserve(entities.size());
            for (const auto& entity : entities) {
              EntityResult result;
              result.label = entity.label;
              result.text = entity.text;
              result.start = static_cast<double>(entity.start);
              result.end = static_cast<double>(entity.end);
              result.score = static_cast<double>(entity.score);
              rowOut.push_back(std::move(result));
            }
            out.push_back(std::move(rowOut));
          }
          return out;
        });
  #endif
  }

std::shared_ptr<Promise<void>> NitroTextNer::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextNer>(shared_from_this())]() {
    {
      std::unique_lock lock(self->mutex_);
      self->engine_.reset();
      self->labels_.clear();
    }
    ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
  });
  claim.release();
  return task;
}

std::vector<ExecutionEvidence> NitroTextNer::executionEvidence() {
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
