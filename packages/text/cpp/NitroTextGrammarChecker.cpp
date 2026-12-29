#include "NitroTextGrammarChecker.hpp"

#include <algorithm>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "grammar/GrammarEngine.hpp"
#include "model/ConfigConversion.hpp"
#include "model/ModelContract.hpp"
#include "model/ScalarConfig.hpp"
#include "model/SessionFactory.hpp"
#include "model/TextModelEngines.hpp"
#include "platform/ModelBytes.hpp"
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::GrammarOutcome;
using ::nitro::onnx::text::GrammarSentenceOutcome;
using ::nitro::onnx::text::TaskKind;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;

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

GrammarSuggestion toSpec(const ::nitro::onnx::text::GrammarRuleSuggestion& rule) {
  GrammarSuggestion out;
  out.source = "rule";
  out.ruleId = rule.ruleId;
  out.start = static_cast<double>(rule.start);
  out.end = static_cast<double>(rule.end);
  out.message = rule.message;
  return out;
}

}  // namespace

NitroTextGrammarChecker::NitroTextGrammarChecker() : HybridObject(TAG) {}
NitroTextGrammarChecker::~NitroTextGrammarChecker() = default;

std::shared_ptr<Promise<void>> NitroTextGrammarChecker::load(const TextModelConfig& config) {
  LoadClaim claim(mutex_, state_);

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextGrammarChecker>(shared_from_this()), config]() {
        std::shared_ptr<::nitro::onnx::text::GrammarEngine> engine;
        try {
          auto nativeConfig = ::nitro::onnx::text::modelConfigFromSpec(config);
          if (nativeConfig.task != TaskKind::Classification) {
            throw TextException(TextErrorCode::ConfigInvalid, "grammar needs task: 'classification'");
          }
          if (nativeConfig.logits.empty()) {
            throw TextException(TextErrorCode::ConfigInvalid, "grammar needs outputs.logits");
          }
          if (nativeConfig.id2label.empty()) {
            throw TextException(TextErrorCode::ConfigInvalid, "grammar needs id2label");
          }

          // By path: nothing here publishes a weight digest, so ONNX Runtime can
          // open the graph itself and resolve an external-data shard next to it.
          const auto loaded = ::nitro::onnx::text::loadTextModelSessionFromFile(config.model, nativeConfig);
          const auto contract = ::nitro::onnx::text::resolveContract(nativeConfig, loaded.metadata);
          if (contract.id2label.size() == 1 &&
              contract.activation != ::nitro::onnx::text::Activation::None) {
            throw TextException(TextErrorCode::ConfigInvalid,
                                "a single-logit model requires activation 'none'");
          }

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
          const bool tokenizerTruncates = config.tokenizer.value().truncation.has_value() &&
                                          config.tokenizer.value().truncation.value() ==
                                              Truncation::LONGEST;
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
          auto classifierEngine = ::nitro::onnx::text::TextClassifierEngine::create(
              loaded.session, std::move(adapter), contract, std::move(nativeConfig));
          engine = ::nitro::onnx::text::GrammarEngine::create(classifierEngine, contract.id2label,
                                                             contract.maxBatchSize);
          if (engine == nullptr) {
            throw TextException(TextErrorCode::ModelLoadFailed, "grammar engine could not be created");
          }
        } catch (...) {
          std::unique_lock lock(self->mutex_);
          self->state_ = State::Idle;
          throw;
        }

        std::unique_lock lock(self->mutex_);
        self->engine_ = std::move(engine);
        self->state_ = State::Loaded;
      });
  claim.release();
  return task;
}

bool NitroTextGrammarChecker::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<GrammarReport>> NitroTextGrammarChecker::check(const std::string& text) {
  if (::nitro::onnx::text::validateUtf8(text) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }
  if (::nitro::onnx::text::isBlankText(text)) {
    throw TextException(TextErrorCode::EmptyText, "check() needs some text");
  }

  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};
  return ::nitro::onnx::text::spawnAdmitted<Promise<GrammarReport>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextGrammarChecker>(shared_from_this()), text]() {
        ::nitro::onnx::text::SyncRunGuard guard{self->inFlight_};
        std::shared_ptr<::nitro::onnx::text::GrammarEngine> engine;
        {
          std::unique_lock lock(self->mutex_);
          engine = self->engine_;
        }
        if (engine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
        }

        const GrammarOutcome outcome = engine->check(text);
        GrammarReport report;
        report.sentences.reserve(outcome.sentences.size());
        for (const GrammarSentenceOutcome& sentence : outcome.sentences) {
          GrammarSentenceCheck entry;
          entry.start = static_cast<double>(sentence.start);
          entry.end = static_cast<double>(sentence.end);
          entry.label = sentence.label;
          entry.score = static_cast<double>(sentence.score);
          entry.isProbability = sentence.isProbability;
          entry.suggestions.reserve(sentence.suggestions.size());
          for (const auto& rule : sentence.suggestions) entry.suggestions.push_back(toSpec(rule));
          report.sentences.push_back(std::move(entry));
        }
        return report;
      });
}

std::shared_ptr<Promise<void>> NitroTextGrammarChecker::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextGrammarChecker>(shared_from_this())]() {
        {
          std::unique_lock lock(self->mutex_);
          self->engine_.reset();
        }
        ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
      });
  claim.release();
  return task;
}

std::vector<ExecutionEvidence> NitroTextGrammarChecker::executionEvidence() {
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
