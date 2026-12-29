#include "NitroTextRewriter.hpp"

#include <cmath>
#include <string>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "model/ModelContract.hpp"
#include "model/ConfigConversion.hpp"
#include "model/ScalarConfig.hpp"
#include "model/Seq2SeqEngine.hpp"
#include "platform/ModelBytes.hpp"
#include "rewrite/RewriteProfile.hpp"
#include "tokenizer/tokenizer_adapter.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::ModelConfig;
using ::nitro::onnx::text::RewriteProfile;
using ::nitro::onnx::text::Seq2SeqEngine;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::TokenizerAdapter;
using ::nitro::onnx::text::platform::readModelBytes;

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

// Every field the engine cannot invent. Checked before any file is opened so a
// missing id reports CONFIG_INVALID instead of MODEL_LOAD_FAILED for a 1.2 GB
// read that was never going to work.
void validateConfig(const RewriteConfig& config) {
  ::nitro::onnx::text::requireCount(config.vocabSize, "vocabSize", true, TextErrorCode::ConfigInvalid);
  ::nitro::onnx::text::requireCount(config.maxLength, "maxLength", true, TextErrorCode::ConfigInvalid);
  ::nitro::onnx::text::requireCount(config.maxNewTokens, "maxNewTokens", true, TextErrorCode::ConfigInvalid);
  if (config.memoryBudgetBytes.has_value()) {
    ::nitro::onnx::text::requireCount(config.memoryBudgetBytes.value(), "memoryBudgetBytes", false,
                                      TextErrorCode::ConfigInvalid);
  }
  const auto& ids = config.specialTokens;
  // Token ids are integer vocabulary indices: reject non-finite values and
  // fractions here as well as in the JS facade, so a decimal cannot truncate
  // on the C++ cast and slip past the same-id guard below.
  const auto isNonNegInt = [](double id) {
    return std::isfinite(id) && id >= 0.0 && std::floor(id) == id;
  };
  if (!isNonNegInt(ids.decoderStart) || !isNonNegInt(ids.eos) || !isNonNegInt(ids.pad)) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "specialTokens.decoderStart/eos/pad must be non-negative integers");
  }
  const auto inVocabulary = [&](double id) { return id >= 0 && id < config.vocabSize; };
  if (!inVocabulary(ids.decoderStart) || !inVocabulary(ids.eos) || !inVocabulary(ids.pad)) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "specialTokens must all fall inside the declared vocabulary");
  }
  if (ids.decoderStart == ids.eos) {
    throw TextException(TextErrorCode::ConfigInvalid, "decoderStart and eos cannot be the same id");
  }
}

// `RewriteProfile` does not know the spec enum: the profile stays testable
// without Nitro, and this mapping is the only place the two meet.
RewriteGuard toSpecGuard(::nitro::onnx::text::RewriteOutputGuard guard) {
  switch (guard) {
    case ::nitro::onnx::text::RewriteOutputGuard::TrailingEllipsis:
      return RewriteGuard::TRAILING_ELLIPSIS;
    case ::nitro::onnx::text::RewriteOutputGuard::None:
      break;
  }
  return RewriteGuard::NONE;
}

}  // namespace

struct NitroTextRewriter::Session {
  std::shared_ptr<const Seq2SeqEngine> engine;
  std::shared_ptr<const TokenizerAdapter> tokenizer;
  std::shared_ptr<const RewriteProfile> profile;
};

NitroTextRewriter::NitroTextRewriter() : HybridObject(TAG) {}
NitroTextRewriter::~NitroTextRewriter() = default;

std::shared_ptr<Promise<void>> NitroTextRewriter::load(const RewriteConfig& config) {
  LoadClaim claim(mutex_, state_);
  validateConfig(config);

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextRewriter>(shared_from_this()), config]() {
    std::shared_ptr<Session> session;
    try {
      // The graphs are opened by path rather than read into memory: nothing on
      // this object reports a digest, so there is no buffer that has to be the
      // one that was hashed, and ONNX Runtime can then resolve an artifact whose
      // weights sit in `external_data` shards next to the `.onnx`. It also keeps
      // a 374 MB fp32 graph out of the JS thread's heap. The tokenizer is still
      // parsed from bytes - the Rust adapter takes them and reports nothing.

      ::nitro::onnx::text::Seq2SeqLimits limits;
      limits.ids.decoderStart = static_cast<std::int32_t>(config.specialTokens.decoderStart);
      limits.ids.eos = static_cast<std::int32_t>(config.specialTokens.eos);
      limits.ids.pad = static_cast<std::int32_t>(config.specialTokens.pad);
      limits.vocabSize = static_cast<std::size_t>(config.vocabSize);
      limits.maxSourceTokens = static_cast<std::size_t>(config.maxLength);
      limits.maxNewTokens = static_cast<std::size_t>(config.maxNewTokens);
      limits.memoryBudgetBytes = config.memoryBudgetBytes.value_or(0) > 0
                                     ? static_cast<std::size_t>(config.memoryBudgetBytes.value())
                                     : 0;

      ModelConfig rewriteConfig;
      rewriteConfig.executionProviders = ::nitro::onnx::text::epPreferencesFromSpec(
          config.executionProviders, config.provider, &rewriteConfig.excludedProviders);
      const auto threads = ::nitro::onnx::text::threadCountsFromSpec(
          config.intraOpThreads, config.interOpThreads);
      rewriteConfig.intraOpThreads = threads.first;
      rewriteConfig.interOpThreads = threads.second;
      rewriteConfig.profilingFilePrefix = config.profilingFilePrefix;
      auto engine = std::make_shared<const Seq2SeqEngine>(
          ::nitro::onnx::text::loadTextModelSessionFromFile(config.encoder, rewriteConfig),
          ::nitro::onnx::text::loadTextModelSessionFromFile(config.decoder, rewriteConfig),
          limits);

      ::nitro::onnx::text::TokenizerError tokenizerError = ::nitro::onnx::text::TokenizerError::None;
      auto tokenizer = std::shared_ptr<const TokenizerAdapter>(
          TokenizerAdapter::fromJson(readModelBytes(config.tokenizer), &tokenizerError));
      if (tokenizer == nullptr) {
        if (tokenizerError == ::nitro::onnx::text::TokenizerError::AbiMismatch) {
          throw TextException(TextErrorCode::TokenizerAbiMismatch,
                              "the prebuilt tokenizer library does not match this build");
        }
        throw TextException(TextErrorCode::ModelLoadFailed, "tokenizer.json could not be parsed");
      }

      ::nitro::onnx::text::RewriteConfig profileConfig;
      profileConfig.promptPrefix = config.promptPrefix.value_or("");
      profileConfig.appendSourceEos = true;
      profileConfig.sourceEosId = limits.ids.eos;

      session = std::make_shared<Session>();
      session->engine = engine;
      session->tokenizer = tokenizer;
      session->profile = std::make_shared<const RewriteProfile>(*engine, *tokenizer, std::move(profileConfig));
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    std::unique_lock lock(self->mutex_);
    self->session_ = std::move(session);
    self->state_ = State::Loaded;
  });
  claim.release();
  return task;
}

bool NitroTextRewriter::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<RewriteResult>> NitroTextRewriter::rewrite(const std::string& text) {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  // A cancel that arrived while nothing was running belongs to the past run.
  cancelled_.store(false);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};
  return ::nitro::onnx::text::spawnAdmitted<Promise<RewriteResult>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextRewriter>(shared_from_this()), text]() {
        ::nitro::onnx::text::SyncRunGuard guard{self->inFlight_};
        std::shared_ptr<const Session> session;
        {
          std::unique_lock lock(self->mutex_);
          session = self->session_;
        }
        if (session == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
        }

        const auto outcome = session->profile->rewrite(text, [self] { return self->cancelled_.load(); });

        RewriteResult result;
        result.text = outcome.text;
        result.truncated = outcome.truncated;
        result.decodeFailed = outcome.decodeFailed;
        result.guard = toSpecGuard(outcome.guard);
        return result;
      });
}

void NitroTextRewriter::cancel() {
  cancelled_.store(true);
}

std::shared_ptr<Promise<void>> NitroTextRewriter::unload() {
  if (!::nitro::onnx::text::beginUnload(mutex_, state_, inFlight_)) {
    return Promise<void>::async([] {});
  }
  std::shared_ptr<const Session> dropped;
  {
    std::unique_lock lock(mutex_);
    dropped = std::move(session_);
    session_ = nullptr;
  }
  ::nitro::onnx::text::finishUnload(mutex_, state_);
  return Promise<void>::async([dropped = std::move(dropped)] {});
}

std::vector<ExecutionEvidence> NitroTextRewriter::executionEvidence() {
  std::unique_lock lock(mutex_);
  if (state_ != State::Loaded || session_ == nullptr || session_->engine == nullptr) {
    return {};
  }
  ::nitro::onnx::text::assertNoRunInFlight(inFlight_);
  const auto evidence = session_->engine->executionEvidence();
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