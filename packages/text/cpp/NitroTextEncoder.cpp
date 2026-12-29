#include "NitroTextEncoder.hpp"
#include "LoadState.hpp"
#include "RunAdmission.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <utility>

#include <NitroModules/ArrayBuffer.hpp>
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

NitroTextEncoder::NitroTextEncoder() : HybridObject(TAG) {}
NitroTextEncoder::~NitroTextEncoder() = default;

void NitroTextEncoder::assertLoaded() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextEncoder::assertLoadedUnderLock() {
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

void NitroTextEncoder::assertNoRunInFlight() {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
}

std::string NitroTextEncoder::prefixFor(const std::optional<TextPrefixKind>& kind) const {
  if (!kind.has_value()) return prefixDefault_;
  switch (kind.value()) {
    case TextPrefixKind::QUERY: return prefixQuery_.empty() ? prefixDefault_ : prefixQuery_;
    case TextPrefixKind::PASSAGE: return prefixPassage_.empty() ? prefixDefault_ : prefixPassage_;
  }
  return prefixDefault_;
}

std::shared_ptr<Promise<void>> NitroTextEncoder::load(const TextModelConfig& config) {
  LoadClaim claim(mutex_, state_);

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextEncoder>(shared_from_this()), config]() {
    std::shared_ptr<::nitro::onnx::text::TextEncoderEngine> engine;
    // The engine takes nativeConfig by value, so anything the object keeps is
    // copied out before the move. Parsing lives inside the try: a spec that
    // fails to convert must not leave the object stuck in Loading.
    std::string prefixDefault;
    std::string prefixQuery;
    std::string prefixPassage;
    try {
      auto nativeConfig = ::nitro::onnx::text::modelConfigFromSpec(config);
      prefixDefault = nativeConfig.prefixDefault;
      prefixQuery = nativeConfig.prefixQuery;
      prefixPassage = nativeConfig.prefixPassage;
      // By path: nothing here publishes a weight digest, so ONNX Runtime can open
      // the graph itself and resolve an external-data shard next to it.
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

      // Truncation is decided here because only now are both caps known: the
      // tokenizer's own (if the caller asked for it) and the model's.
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
      engine = ::nitro::onnx::text::TextEncoderEngine::create(loaded.session, std::move(adapter), contract,
                                                              std::move(nativeConfig));
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    {
      std::unique_lock lock(self->mutex_);
        self->engine_ = std::move(engine);
        // Prefixes live next to the engine: they arrive in the same config but
        // are chosen per call, which is a decision the object owns.
        self->prefixDefault_ = std::move(prefixDefault);
        self->prefixQuery_ = std::move(prefixQuery);
        self->prefixPassage_ = std::move(prefixPassage);
        self->state_ = State::Loaded;
      }
    });
  claim.release();
  return task;
  }

  bool NitroTextEncoder::isLoaded() {
    std::unique_lock lock(mutex_);
    return state_ == State::Loaded;
  }

  std::shared_ptr<Promise<EmbeddingResult>> NitroTextEncoder::encode(
      const std::vector<std::string>& texts, const std::optional<EncodeKindOptions>& options) {
    assertLoaded();
    assertNoRunInFlight();
    ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

    const std::string prefix = prefixFor(options.has_value() ? options->kind : std::nullopt);

    return ::nitro::onnx::text::spawnAdmitted<Promise<EmbeddingResult>>(sync,
        [self = std::dynamic_pointer_cast<NitroTextEncoder>(shared_from_this()), texts, prefix]() {
          RunGuard guard{self->inFlight_};
          std::shared_ptr<::nitro::onnx::text::TextEncoderEngine> engine;
          {
            std::unique_lock lock(self->mutex_);
            self->assertLoadedUnderLock();
            engine = self->engine_;
          }
          if (engine == nullptr) {
            throw TextException(TextErrorCode::NotLoaded, "the encoder has no engine");
          }
          const auto output = engine->encode(texts, prefix);

          auto buffer = ArrayBuffer::allocate(output.values.size() * sizeof(float));
          std::memcpy(buffer->data(), output.values.data(), output.values.size() * sizeof(float));

          EmbeddingResult result;
          result.data = buffer;
          result.count = static_cast<double>(output.count);
          result.dimension = static_cast<double>(output.dimension);
          return result;
        });
  }

  std::shared_ptr<Promise<EmbeddingResult>> NitroTextEncoder::encodeIds(
      const TokenIdBatch& batch, const std::optional<EncodeKindOptions>&) {
  #ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
    throw TextException(TextErrorCode::UnsupportedTask,
                        "tokenizer is compiled in; use encode(text) instead of encodeIds()");
  #else
    assertLoaded();

    // Conversions throw synchronously; they must run before the reservation or
    // the object would stay RUN_IN_PROGRESS with no Promise to release it.
    auto ids = ::nitro::onnx::text::idRowsFromSpec(batch.ids);
    std::optional<std::vector<std::vector<std::uint8_t>>> mask;
    if (batch.attentionMask.has_value()) mask = ::nitro::onnx::text::maskRowsFromSpec(batch.attentionMask.value());
    assertNoRunInFlight();
    ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

    return ::nitro::onnx::text::spawnAdmitted<Promise<EmbeddingResult>>(sync,
        [self = std::dynamic_pointer_cast<NitroTextEncoder>(shared_from_this()), ids = std::move(ids),
         mask = std::move(mask)]() {
          RunGuard guard{self->inFlight_};
          std::shared_ptr<::nitro::onnx::text::TextEncoderEngine> engine;
          {
            std::unique_lock lock(self->mutex_);
            self->assertLoadedUnderLock();
            engine = self->engine_;
          }
          if (engine == nullptr) {
            throw TextException(TextErrorCode::NotLoaded, "the encoder has no engine");
          }
          const auto output = engine->encodeIds(ids, mask.has_value() ? &mask.value() : nullptr);

          auto buffer = ArrayBuffer::allocate(output.values.size() * sizeof(float));
          std::memcpy(buffer->data(), output.values.data(), output.values.size() * sizeof(float));

          EmbeddingResult result;
          result.data = buffer;
          result.count = static_cast<double>(output.count);
          result.dimension = static_cast<double>(output.dimension);
          return result;
        });
  #endif
  }

  std::shared_ptr<Promise<double>> NitroTextEncoder::similarity(const std::string& a, const std::string& b,
                                                               const std::optional<SimilarityOptions>& options) {
    assertLoaded();
  #ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
    // Before the in-flight bump: a synchronous throw must not leave the counter
    // behind, or later encodeIds() calls would report RUN_IN_PROGRESS.
    throw TextException(TextErrorCode::UnsupportedTask,
                        "tokenizer component is not compiled in; use encodeIds()");
  #endif
    assertNoRunInFlight();
    ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

    const std::string prefixA = prefixFor(options.has_value() ? options->kindA : std::nullopt);
    const std::string prefixB = prefixFor(options.has_value() ? options->kindB : std::nullopt);

    return ::nitro::onnx::text::spawnAdmitted<Promise<double>>(sync,
        [self = std::dynamic_pointer_cast<NitroTextEncoder>(shared_from_this()), a, b, prefixA, prefixB]() {
          // The bump happened above, so the guard has to exist before any throw.
          RunGuard guard{self->inFlight_};
          std::shared_ptr<::nitro::onnx::text::TextEncoderEngine> engine;
          {
            std::unique_lock lock(self->mutex_);
            self->assertLoadedUnderLock();
            engine = self->engine_;
          }
          if (engine == nullptr) {
            throw TextException(TextErrorCode::NotLoaded, "the encoder has no engine");
          }
          return engine->similarity(a, b, prefixA, prefixB);
        });
  }

std::vector<ExecutionEvidence> NitroTextEncoder::executionEvidence() {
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

std::shared_ptr<Promise<void>> NitroTextEncoder::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextEncoder>(shared_from_this())]() {
    {
      std::unique_lock lock(self->mutex_);
      self->engine_.reset();
      self->prefixDefault_.clear();
      self->prefixQuery_.clear();
      self->prefixPassage_.clear();
    }
    ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
  });
  claim.release();
  return task;
}

}  // namespace margelo::nitro::onnx::text
