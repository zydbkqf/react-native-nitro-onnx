#include "NitroTextClassifier.hpp"
#include "LoadState.hpp"
#include "RunAdmission.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "model/ConfigConversion.hpp"
#include "model/IdBatchConversion.hpp"
#include "model/ScalarConfig.hpp"
#include "model/SessionFactory.hpp"
#include "model/TextModelEngines.hpp"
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

}  // namespace

NitroTextClassifier::NitroTextClassifier() : HybridObject(TAG) {}
NitroTextClassifier::~NitroTextClassifier() = default;

void NitroTextClassifier::assertLoaded() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextClassifier::assertLoadedUnderLock() {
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

void NitroTextClassifier::assertNoRunInFlight() {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
}

std::shared_ptr<Promise<void>> NitroTextClassifier::load(const TextModelConfig& config) {
  LoadClaim claim(mutex_, state_);

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextClassifier>(shared_from_this()), config]() {
    std::shared_ptr<::nitro::onnx::text::TextClassifierEngine> engine;
    // nativeConfig is moved into the engine below, so the label table has to be
    // copied out first or it would be read from a moved-from vector. Parsing it
    // lives inside the try: a spec that fails to convert must not leave the
    // object stuck in Loading, where unload() would refuse to run.
    std::vector<std::string> id2label;
    try {
      auto nativeConfig = ::nitro::onnx::text::modelConfigFromSpec(config);
      id2label = nativeConfig.id2label;
      // By path: this object publishes no digest of the weights, so nothing has
      // to be the one buffer that was hashed, and ONNX Runtime can then resolve
      // an artifact whose initializers live in an external-data shard.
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
      if (limit > 0) {
        if (adapter->setTruncation(limit) != ::nitro::onnx::text::TokenizerError::None) {
          throw TextException(TextErrorCode::ConfigInvalid, "truncation could not be configured");
        }
      }

#endif
      engine = ::nitro::onnx::text::TextClassifierEngine::create(loaded.session, std::move(adapter), contract,
                                                               std::move(nativeConfig));
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    {
      std::unique_lock lock(self->mutex_);
        self->engine_ = std::move(engine);
        self->id2label_ = std::move(id2label);
        self->state_ = State::Loaded;
      }
    });
  claim.release();
  return task;
  }

  bool NitroTextClassifier::isLoaded() {
    std::unique_lock lock(mutex_);
    return state_ == State::Loaded;
  }

  std::shared_ptr<Promise<std::vector<ClassificationResult>>> NitroTextClassifier::classify(
      const std::vector<std::string>& texts, const std::optional<ClassifyOptions>& options) {
    assertLoaded();
  #ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
    // Checked before the in-flight bump: a synchronous throw must not leave the
    // counter behind, or every later ids call would report RUN_IN_PROGRESS.
    throw TextException(TextErrorCode::UnsupportedTask,
                        "tokenizer component is not compiled in; use classifyIds()");
  #endif

    // `all` wins over topK; a call that asks for neither keeps the single best
    // label, which is what a caller showing a category wants by default.
    // Parsed before the reservation: a bad topK must not occupy the object.
    bool all = options.has_value() && options->all.value_or(false);
    size_t topK = 1;
    if (options.has_value() && options->topK.has_value()) {
      const double value = options->topK.value();
      if (!std::isfinite(value) || value < 1.0 || value != std::trunc(value) ||
          value > 9007199254740991.0) {
        throw TextException(TextErrorCode::ConfigInvalid, "topK must be a positive integer");
      }
      topK = static_cast<size_t>(value);
    }
    assertNoRunInFlight();
    ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

    return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<ClassificationResult>>>(sync,
        [self = std::dynamic_pointer_cast<NitroTextClassifier>(shared_from_this()), texts, topK, all]() {
          RunGuard guard{self->inFlight_};
          std::shared_ptr<::nitro::onnx::text::TextClassifierEngine> engine;
          std::vector<std::string> labels;
          {
            std::unique_lock lock(self->mutex_);
            self->assertLoadedUnderLock();
            engine = self->engine_;
            labels = self->id2label_;
          }
          if (engine == nullptr) {
            throw TextException(TextErrorCode::NotLoaded, "the classifier has no engine");
          }
          const auto outcome = engine->classify(texts, topK, all);

          std::vector<ClassificationResult> results;
          results.reserve(outcome.rows.size());
          for (const auto& row : outcome.rows) {
            ClassificationResult result;
            result.isProbability = outcome.isProbability;
            result.labels.reserve(row.size());
            for (const auto& scored : row) {
              ClassificationLabel label;
              label.id = static_cast<double>(scored.id);
              label.label = scored.id >= 0 && static_cast<size_t>(scored.id) < labels.size()
                                ? labels[static_cast<size_t>(scored.id)]
                                : std::string();
              label.score = scored.score;
              result.labels.push_back(std::move(label));
            }
            results.push_back(std::move(result));
          }
          return results;
        });
  }

  std::shared_ptr<Promise<std::vector<ClassificationResult>>> NitroTextClassifier::classifyIds(
      const TokenIdBatch& batch, const std::optional<ClassifyOptions>& options) {
  #ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
    throw TextException(TextErrorCode::UnsupportedTask,
                        "tokenizer is compiled in; use classify(text) instead of classifyIds()");
  #else
    assertLoaded();

    // Every synchronous failure has to happen before the reservation, otherwise
    // the object stays RUN_IN_PROGRESS forever with no Promise to release it.
    bool all = options.has_value() && options->all.value_or(false);
    size_t topK = 1;
    if (options.has_value() && options->topK.has_value()) {
      const double value = options->topK.value();
      if (!std::isfinite(value) || value < 1.0 || value != std::trunc(value) ||
          value > 9007199254740991.0) {
        throw TextException(TextErrorCode::ConfigInvalid, "topK must be a positive integer");
      }
      topK = static_cast<size_t>(value);
    }
    auto ids = ::nitro::onnx::text::idRowsFromSpec(batch.ids);
    std::optional<std::vector<std::vector<std::uint8_t>>> mask;
    if (batch.attentionMask.has_value()) mask = ::nitro::onnx::text::maskRowsFromSpec(batch.attentionMask.value());
    assertNoRunInFlight();
    ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

    return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<ClassificationResult>>>(sync,
        [self = std::dynamic_pointer_cast<NitroTextClassifier>(shared_from_this()), ids = std::move(ids),
         mask = std::move(mask), topK, all]() {
          RunGuard guard{self->inFlight_};
          std::shared_ptr<::nitro::onnx::text::TextClassifierEngine> engine;
          std::vector<std::string> labels;
          {
            std::unique_lock lock(self->mutex_);
            self->assertLoadedUnderLock();
            engine = self->engine_;
            labels = self->id2label_;
          }
          if (engine == nullptr) {
            throw TextException(TextErrorCode::NotLoaded, "the classifier has no engine");
          }
          const auto outcome = engine->classifyIds(ids, mask.has_value() ? &mask.value() : nullptr, topK, all);

          std::vector<ClassificationResult> results;
          results.reserve(outcome.rows.size());
          for (const auto& row : outcome.rows) {
            ClassificationResult result;
            result.isProbability = outcome.isProbability;
            result.labels.reserve(row.size());
            for (const auto& scored : row) {
              ClassificationLabel label;
              label.id = static_cast<double>(scored.id);
              label.label = scored.id >= 0 && static_cast<size_t>(scored.id) < labels.size()
                                ? labels[static_cast<size_t>(scored.id)]
                                : std::string();
              label.score = scored.score;
              result.labels.push_back(std::move(label));
            }
            results.push_back(std::move(result));
          }
          return results;
        });
  #endif
  }

std::shared_ptr<Promise<void>> NitroTextClassifier::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextClassifier>(shared_from_this())]() {
    {
      std::unique_lock lock(self->mutex_);
      self->engine_.reset();
      self->id2label_.clear();
    }
    ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
  });
  claim.release();
  return task;
}

std::vector<ExecutionEvidence> NitroTextClassifier::executionEvidence() {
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
