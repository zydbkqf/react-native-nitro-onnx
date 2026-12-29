#include "NitroTextReranker.hpp"
#include "LoadState.hpp"
#include "RunAdmission.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "model/ConfigConversion.hpp"
#include "model/SessionFactory.hpp"
#include "model/TextRerankerEngine.hpp"
#include "platform/ModelBytes.hpp"
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace margelo::nitro::onnx::text {

using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;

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

void assertWellFormed(const std::string& value, const char* name) {
  size_t badByte = 0;
  if (::nitro::onnx::text::validateUtf8(value, &badByte) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput,
                        std::string(name) + " is not well-formed UTF-8 at byte " + std::to_string(badByte));
  }
}

bool isBlank(const std::string& value) {
  return std::all_of(value.begin(), value.end(), [](char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
  });
}

}  // namespace

NitroTextReranker::NitroTextReranker() : HybridObject(TAG) {}
NitroTextReranker::~NitroTextReranker() = default;

void NitroTextReranker::assertLoaded() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextReranker::assertLoadedUnderLock() {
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

void NitroTextReranker::assertNoRunInFlight() {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
}

std::shared_ptr<Promise<void>> NitroTextReranker::load(const TextModelConfig& config) {
  LoadClaim claim(mutex_, state_);

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextReranker>(shared_from_this()), config]() {
    std::shared_ptr<::nitro::onnx::text::TextRerankerEngine> engine;
    bool isProbability = false;
    try {
      auto nativeConfig = ::nitro::onnx::text::modelConfigFromSpec(config);
      // By path: no result from this object carries a weight digest, so nothing
      // has to be the buffer that was hashed; ONNX Runtime then resolves an
      // external-data shard next to the `.onnx` itself.
      const auto loaded = ::nitro::onnx::text::loadTextModelSessionFromFile(config.model, nativeConfig);
      const auto contract = ::nitro::onnx::text::resolveContract(nativeConfig, loaded.metadata);
      isProbability = contract.isProbability();

      ::nitro::onnx::text::AdapterPtr adapter;
      size_t budget = 0;
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
      if (!config.tokenizer.has_value()) {
        throw TextException(TextErrorCode::ConfigInvalid, "task 'rerank' needs a tokenizer config");
      }
      ::nitro::onnx::text::TokenizerError tokenizerError = ::nitro::onnx::text::TokenizerError::None;
      adapter = ::nitro::onnx::text::TokenizerAdapter::fromJson(
          ::nitro::onnx::text::platform::readModelBytes(config.tokenizer.value().tokenizer), &tokenizerError);
      if (adapter == nullptr) {
        if (tokenizerError == ::nitro::onnx::text::TokenizerError::AbiMismatch) {
          throw TextException(TextErrorCode::TokenizerAbiMismatch,
                              "the prebuilt tokenizer library does not match this build");
        }
        throw TextException(TextErrorCode::ModelLoadFailed, "tokenizer.json could not be parsed");
      }
      // §3.2: the model path uses maxSequenceLength as its single budget; the
      // tokenizer's own `maxTokenLength` / `truncation` do not apply here.
      budget = contract.sequenceLength;
      const auto strategy = config.tokenizer.value().pairTruncation.has_value() &&
                                    config.tokenizer.value().pairTruncation.value() == PairTruncation::LONGEST_FIRST
                                ? ::nitro::onnx::text::PairTruncationStrategy::LongestFirst
                                : ::nitro::onnx::text::PairTruncationStrategy::OnlySecond;
      if (budget > 0) {
        if (adapter->setTruncation(budget, strategy) != ::nitro::onnx::text::TokenizerError::None) {
          throw TextException(TextErrorCode::ConfigInvalid, "pair truncation could not be configured");
        }
      }
#endif
      engine = ::nitro::onnx::text::TextRerankerEngine::create(loaded.session, std::move(adapter), contract,
                                                              std::move(nativeConfig), budget);
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    {
      std::unique_lock lock(self->mutex_);
      self->engine_ = std::move(engine);
      self->isProbability_ = isProbability;
      self->state_ = State::Loaded;
    }
  });
  claim.release();
  return task;
}

bool NitroTextReranker::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<RankedDocument>>> NitroTextReranker::rerank(
    const std::string& query, const std::vector<std::string>& documents,
    const std::optional<RerankOptions>& options) {
  assertLoaded();
#ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer component is not compiled in; task 'rerank' is unavailable");
#else

  // §5.11 order: options -> query Unicode + non-empty -> documents Unicode ->
  // empty list -> topK 0 -> inference. Every check is before the reservation.
  size_t topK = documents.size();
  if (options.has_value() && options->topK.has_value()) {
    const double value = options->topK.value();
    if (!std::isfinite(value) || value < 0.0 || value != std::trunc(value) ||
        value > 9007199254740991.0) {
      throw TextException(TextErrorCode::ConfigInvalid, "topK must be a non-negative integer");
    }
    topK = static_cast<size_t>(value);
  }
  assertWellFormed(query, "query");
  if (isBlank(query)) {
    throw TextException(TextErrorCode::EmptyText, "query must not be empty");
  }
  for (size_t i = 0; i < documents.size(); ++i) {
    assertWellFormed(documents[i], ("documents[" + std::to_string(i) + "]").c_str());
  }
  if (documents.empty()) return Promise<std::vector<RankedDocument>>::async([]() {
    return std::vector<RankedDocument>{};
  });
  if (topK == 0) return Promise<std::vector<RankedDocument>>::async([]() {
    return std::vector<RankedDocument>{};
  });

  assertNoRunInFlight();
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<RankedDocument>>>(sync,
      [self = std::dynamic_pointer_cast<NitroTextReranker>(shared_from_this()), query, documents, topK]() {
        RunGuard guard{self->inFlight_};
        std::shared_ptr<::nitro::onnx::text::TextRerankerEngine> engine;
        bool isProbability = false;
        {
          std::unique_lock lock(self->mutex_);
          self->assertLoadedUnderLock();
          engine = self->engine_;
          isProbability = self->isProbability_;
        }
        if (engine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "the reranker has no engine");
        }

        const auto ranked = engine->rerank(query, documents, topK);
        std::vector<RankedDocument> results;
        results.reserve(ranked.size());
        for (const auto& entry : ranked) {
          RankedDocument document;
          document.index = static_cast<double>(entry.index);
          document.score = entry.score;
          document.isProbability = isProbability;
          results.push_back(std::move(document));
        }
        return results;
      });
#endif
}

std::shared_ptr<Promise<void>> NitroTextReranker::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextReranker>(shared_from_this())]() {
    {
      std::unique_lock lock(self->mutex_);
      self->engine_.reset();
    }
    ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
  });
  claim.release();
  return task;
}

std::vector<ExecutionEvidence> NitroTextReranker::executionEvidence() {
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
