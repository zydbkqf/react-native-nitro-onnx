#include "NitroTextSemanticMatcher.hpp"

#include "LoadState.hpp"
#include "RunAdmission.hpp"

#include <algorithm>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "base/sha256.hpp"
#include "base/utf8_offset.hpp"
#include "model/ConfigConversion.hpp"
#include "model/MatchDecision.hpp"
#include "model/NliEngine.hpp"
#include "model/SessionFactory.hpp"
#include "platform/ModelBytes.hpp"
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace margelo::nitro::onnx::text {

using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
namespace model = ::nitro::onnx::text::model;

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

// §8.5: an empty reference encodes to the pair template alone. Both entry
// points (load and setReferences) apply this, because a rule that holds in one
// and not the other leaves the object in a state no test can describe.
void validateReferences(const std::vector<std::string>& references) {
  if (references.empty()) {
    throw TextException(TextErrorCode::ConfigInvalid, "references must hold at least one candidate");
  }
  for (size_t i = 0; i < references.size(); ++i) {
    if (::nitro::onnx::text::isBlankText(references[i])) {
      throw TextException(TextErrorCode::ConfigInvalid,
                          "references[" + std::to_string(i) + "] is empty or whitespace");
    }
  }
}

model::PairTruncationPolicy policyFromSpec(const std::optional<PairTruncationPolicy>& policy) {
  if (!policy.has_value()) return model::PairTruncationPolicy::TruncateAnswer;
  switch (policy.value()) {
    case PairTruncationPolicy::TRUNCATE_ANSWER: return model::PairTruncationPolicy::TruncateAnswer;
    case PairTruncationPolicy::TRUNCATE_LONGEST: return model::PairTruncationPolicy::TruncateLongest;
    case PairTruncationPolicy::ERROR: return model::PairTruncationPolicy::Error;
  }
  return model::PairTruncationPolicy::TruncateAnswer;
}

MatchLabel labelFromDecision(model::MatchLabel label) {
  switch (label) {
    case model::MatchLabel::Equivalent: return MatchLabel::EQUIVALENT;
    case model::MatchLabel::Partial: return MatchLabel::PARTIAL;
    case model::MatchLabel::Contradiction: return MatchLabel::CONTRADICTION;
    case model::MatchLabel::Unrelated: return MatchLabel::UNRELATED;
  }
  return MatchLabel::UNRELATED;
}

PairTruncationPolicy policyToSpec(model::PairTruncationPolicy policy) {
  switch (policy) {
    case model::PairTruncationPolicy::TruncateAnswer: return PairTruncationPolicy::TRUNCATE_ANSWER;
    case model::PairTruncationPolicy::TruncateLongest: return PairTruncationPolicy::TRUNCATE_LONGEST;
    case model::PairTruncationPolicy::Error: return PairTruncationPolicy::ERROR;
  }
  return PairTruncationPolicy::TRUNCATE_ANSWER;
}

MatchThresholdSource sourceToSpec(model::ThresholdSource source) {
  switch (source) {
    case model::ThresholdSource::Call: return MatchThresholdSource::CALL;
    case model::ThresholdSource::Catalog: return MatchThresholdSource::CATALOG;
    case model::ThresholdSource::Builtin: return MatchThresholdSource::BUILTIN;
  }
  return MatchThresholdSource::BUILTIN;
}

}  // namespace

NitroTextSemanticMatcher::NitroTextSemanticMatcher() : HybridObject(TAG) {}
NitroTextSemanticMatcher::~NitroTextSemanticMatcher() = default;

void NitroTextSemanticMatcher::assertLoaded() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextSemanticMatcher::assertLoadedUnderLock() {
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

void NitroTextSemanticMatcher::assertNoRunInFlight() {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
}

std::shared_ptr<Promise<void>> NitroTextSemanticMatcher::load(const SemanticMatcherConfig& config) {
  LoadClaim claim(mutex_, state_);

  validateReferences(config.references);
  for (size_t i = 0; i < config.references.size(); ++i) {
    assertWellFormed(config.references[i], ("references[" + std::to_string(i) + "]").c_str());
  }

  model::MatchThresholds thresholds = model::MatchThresholds{};
  std::optional<model::MatchThresholds> callThresholds;
  if (config.thresholds.has_value()) {
    model::MatchThresholds given;
    given.contradiction = config.thresholds->contradiction;
    given.equivalent = config.thresholds->equivalent;
    given.partial = config.thresholds->partial;
    if (const auto problem = model::validateThresholds(given); problem.has_value()) {
      throw TextException(TextErrorCode::ConfigInvalid, problem.value());
    }
    callThresholds = given;
  }

  const model::PairTruncationPolicy policy = policyFromSpec(config.truncationPolicy);
  // No catalog ships with this build, so the catalog layer is absent and the
  // source is Call or Builtin. Passing nullopt here is the honest value; a
  // fabricated catalog entry would make `source` a lie.
  const model::ResolvedThresholds resolved = model::resolveThresholds(callThresholds, std::nullopt);
  const std::vector<std::string> references = config.references;

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextSemanticMatcher>(shared_from_this()),
                                   config, policy, resolved, references]() {
    std::shared_ptr<::nitro::onnx::text::NliEngine> engine;
    std::string nliDigest;
    std::string tokenizerDigest;
    try {
      auto nativeConfig = ::nitro::onnx::text::modelConfigFromSpec(config.nli);
      // One read, one hash, one session: `nliArtifactDigest` has to identify the
      // bytes ORT parsed. Reading the path twice - once for the session, once
      // for the digest - leaves a window where the digest describes a file the
      // session never saw, which is exactly what provenance is meant to rule out.
      const std::string nliBytes = ::nitro::onnx::text::platform::readModelBytes(config.nli.model);
      nliDigest = ::nitro::onnx::text::sha256Hex(nliBytes);
      const auto loaded = ::nitro::onnx::text::loadTextModelSession(nliBytes, nativeConfig);
      const auto contract = ::nitro::onnx::text::resolveContract(nativeConfig, loaded.metadata);

      ::nitro::onnx::text::AdapterPtr adapter;
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
      if (!config.nli.tokenizer.has_value()) {
        throw TextException(TextErrorCode::ConfigInvalid, "task 'nli' needs a tokenizer config");
      }
      ::nitro::onnx::text::TokenizerError tokenizerError = ::nitro::onnx::text::TokenizerError::None;
      const auto tokenizerBytes =
          ::nitro::onnx::text::platform::readModelBytes(config.nli.tokenizer.value().tokenizer);
      adapter = ::nitro::onnx::text::TokenizerAdapter::fromJson(tokenizerBytes, &tokenizerError);
      if (adapter == nullptr) {
        if (tokenizerError == ::nitro::onnx::text::TokenizerError::AbiMismatch) {
          throw TextException(TextErrorCode::TokenizerAbiMismatch,
                              "the prebuilt tokenizer library does not match this build");
        }
        throw TextException(TextErrorCode::ModelLoadFailed, "tokenizer.json could not be parsed");
      }
      tokenizerDigest = ::nitro::onnx::text::sha256Hex(tokenizerBytes);
      // §8.6 is enforced by the engine, which needs the *untruncated* token
      // counts of both sides before it can apply a budget. Leaving the
      // tokenizer's own truncation on would silently cut before we measured.
      adapter->setTruncation(0);
#endif
      engine = ::nitro::onnx::text::NliEngine::create(loaded.session, std::move(adapter), contract,
                                                      std::move(nativeConfig), policy);
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    {
      std::unique_lock lock(self->mutex_);
      self->engine_ = std::move(engine);
      self->references_ = references;
      self->thresholds_ = resolved.values;
      self->thresholdSource_ = resolved.source;
      self->policy_ = policy;
      self->nliArtifactDigest_ = nliDigest;
      self->tokenizerDigest_ = tokenizerDigest;
      self->state_ = State::Loaded;
    }
  });
  claim.release();
  return task;
}

bool NitroTextSemanticMatcher::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<void>> NitroTextSemanticMatcher::setReferences(
    const std::vector<std::string>& references) {
  validateReferences(references);
  for (size_t i = 0; i < references.size(); ++i) {
    assertWellFormed(references[i], ("references[" + std::to_string(i) + "]").c_str());
  }
  assertLoaded();
  {
    std::unique_lock lock(mutex_);
    // Replacing the list is a pointer-sized swap under the same mutex `match()`
    // reads it under, so a run either sees the whole old list or the whole new
    // one - never a mix, which would make the result unattributable.
    references_ = references;
  }
  return Promise<void>::async([]() {});
}

std::shared_ptr<Promise<SemanticMatchResult>> NitroTextSemanticMatcher::match(const std::string& answer) {
  assertLoaded();
  assertWellFormed(answer, "answer");

  assertNoRunInFlight();
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

  return ::nitro::onnx::text::spawnAdmitted<Promise<SemanticMatchResult>>(sync,
      [self = std::dynamic_pointer_cast<NitroTextSemanticMatcher>(shared_from_this()), answer]() {
        RunGuard guard{self->inFlight_};
        std::shared_ptr<::nitro::onnx::text::NliEngine> engine;
        std::vector<std::string> references;
        model::MatchThresholds thresholds;
        model::ThresholdSource source;
        model::PairTruncationPolicy policy;
        std::string nliDigest;
        std::string tokenizerDigest;
        {
          std::unique_lock lock(self->mutex_);
          self->assertLoadedUnderLock();
          engine = self->engine_;
          references = self->references_;
          thresholds = self->thresholds_;
          source = self->thresholdSource_;
          policy = self->policy_;
          nliDigest = self->nliArtifactDigest_;
          tokenizerDigest = self->tokenizerDigest_;
        }
        if (engine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "the matcher has no engine");
        }

        SemanticMatchResult result;
        result.algorithm = "match-v1";
        result.truncationPolicy = policyToSpec(policy);
        result.thresholds.source = sourceToSpec(source);
        result.thresholds.contradiction = thresholds.contradiction;
        result.thresholds.equivalent = thresholds.equivalent;
        result.thresholds.partial = thresholds.partial;
        result.provenance.catalogId = "";
        result.provenance.catalogEntryDigest = "";
        result.provenance.catalogEntryDigestVersion = 0;
        result.provenance.nliArtifactDigest = nliDigest;
        result.provenance.tokenizerDigest = tokenizerDigest;

        // §8.5: a blank answer is a legitimate assessment result, not a call
        // error. It never reaches the model, and the truncation flags stay
        // false because it was never tokenized - reporting `true` here would
        // inflate every truncation statistic the caller keeps.
        if (::nitro::onnx::text::isBlankText(answer)) {
          result.label = MatchLabel::UNRELATED;
          result.score = 0.0;
          result.truncation.answer = false;
          result.truncation.reference = false;
          // Absent, not 0: index 0 would claim the first reference matched.
          return result;
        }

        const auto judgements = engine->judge(answer, references);
        const model::MatchDecision decision = model::decide(judgements, thresholds);

        result.label = labelFromDecision(decision.label);
        result.score = decision.score;
        result.truncation.answer = decision.answerTruncated;
        result.truncation.reference = decision.referenceTruncated;
        if (decision.bestIndex >= 0) {
          result.bestReferenceIndex = static_cast<double>(decision.bestIndex);
        }
        result.perReference.reserve(decision.perReference.size());
        for (const auto& entry : decision.perReference) {
          ReferenceJudgement judgement;
          judgement.index = static_cast<double>(entry.index);
          judgement.entailment = entry.entailment;
          judgement.contradiction = entry.contradiction;
          judgement.score = entry.entailment;
          judgement.truncation.answer = entry.answerTruncated;
          judgement.truncation.reference = entry.referenceTruncated;
          result.perReference.push_back(std::move(judgement));
        }
        return result;
      });
}

std::shared_ptr<Promise<void>> NitroTextSemanticMatcher::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextSemanticMatcher>(shared_from_this())]() {
        {
          std::unique_lock lock(self->mutex_);
          self->engine_.reset();
          self->references_.clear();
        }
        ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
      });
  claim.release();
  return task;
}

std::vector<ExecutionEvidence> NitroTextSemanticMatcher::executionEvidence() {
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