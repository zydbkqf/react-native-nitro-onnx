#include "NitroTextDependencyParser.hpp"

#include <cmath>
#include <exception>
#include <string>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "dependency/DependencyLabels.hpp"
#include "dependency/DependencyParserEngine.hpp"
#include "model/SessionFactory.hpp"
#include "model/ConfigConversion.hpp"
#include "platform/ModelBytes.hpp"
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::ModelConfig;
using ::nitro::onnx::text::DependencyLabelStatus;
using ::nitro::onnx::text::DependencyParserEngine;
using ::nitro::onnx::text::DependencyParserOptions;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::platform::readModelBytes;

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

/** Nitrogen numbers are doubles: every limit here is a positive integer. */
size_t positiveInteger(const std::optional<double>& value, size_t fallback, const char* name) {
  if (!value.has_value()) return fallback;
  const double raw = value.value();
  if (!std::isfinite(raw) || raw < 1 || raw != std::trunc(raw) || raw > 9007199254740991.0) {
    throw TextException(TextErrorCode::ConfigInvalid, std::string(name) + " must be a positive integer");
  }
  return static_cast<size_t>(raw);
}

void assertWellFormed(const std::string& value, const char* name) {
  size_t badByte = 0;
  if (::nitro::onnx::text::validateUtf8(value, &badByte) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput,
                        std::string(name) + " is not well-formed UTF-8 at byte " + std::to_string(badByte));
  }
}

void throwLabelFailure(DependencyLabelStatus status) {
  switch (status) {
    case DependencyLabelStatus::MissingRelVocab:
      throw TextException(TextErrorCode::ModelLoadFailed, "labels have no rel_vocab");
    case DependencyLabelStatus::MissingPosVocab:
      throw TextException(TextErrorCode::ModelLoadFailed, "labels have no pos_vocab");
    case DependencyLabelStatus::InvalidJson:
      throw TextException(TextErrorCode::ModelLoadFailed, "labels are not a flat id/name object");
    case DependencyLabelStatus::DuplicateId:
      throw TextException(TextErrorCode::ModelLoadFailed, "labels repeat an id");
    case DependencyLabelStatus::NonDenseIds:
      throw TextException(TextErrorCode::ModelLoadFailed, "label ids are not dense from 0");
    case DependencyLabelStatus::Ok:
      return;
  }
}

}  // namespace

NitroTextDependencyParser::NitroTextDependencyParser() : HybridObject(TAG) {}
NitroTextDependencyParser::~NitroTextDependencyParser() = default;

void NitroTextDependencyParser::assertLoaded() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextDependencyParser::assertLoadedUnderLock() {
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

void NitroTextDependencyParser::assertNoRunInFlight() {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
}

std::shared_ptr<Promise<void>> NitroTextDependencyParser::load(const DependencyParserConfig& config) {
  // State before arguments, as LoadState.hpp describes: a second load() on a
  // loaded parser is ALREADY_LOADED even when the config it carries is invalid,
  // and an invalid first load still reverts to Idle through the claim.
  LoadClaim claim(mutex_, state_);

  if (config.language.has_value() && config.language.value() != "en") {
    throw TextException(TextErrorCode::ConfigInvalid, "v1 only supports language 'en'");
  }
  const size_t maxTokens = positiveInteger(config.maxTokens, 512, "maxTokens");
  const size_t maxBatchSize = positiveInteger(config.maxBatchSize, 8, "maxBatchSize");

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextDependencyParser>(shared_from_this()),
                                   config, maxTokens, maxBatchSize]() {
    std::shared_ptr<DependencyParserEngine> engine;
    try {
#ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
      throw TextException(TextErrorCode::FeatureUnavailable,
                          "tokenizer component is not compiled in; dependency parsing is unavailable");
#else
      ::nitro::onnx::text::DependencyLabelSet labels;
      const auto status =
          ::nitro::onnx::text::parseDependencyLabels(readModelBytes(config.labels), labels);
      throwLabelFailure(status);

      // By path: nothing here publishes a weight digest, so ONNX Runtime can open
      // the graph itself and resolve an external-data shard next to it.
      ModelConfig parserConfig;
      parserConfig.executionProviders = ::nitro::onnx::text::epPreferencesFromSpec(
          config.executionProviders, config.provider, &parserConfig.excludedProviders);
      const auto threads = ::nitro::onnx::text::threadCountsFromSpec(
          config.intraOpThreads, config.interOpThreads);
      parserConfig.intraOpThreads = threads.first;
      parserConfig.interOpThreads = threads.second;
      parserConfig.profilingFilePrefix = config.profilingFilePrefix;
      const auto loaded =
          ::nitro::onnx::text::loadTextModelSessionFromFile(config.model, parserConfig);
      ::nitro::onnx::text::TokenizerError tokenizerError = ::nitro::onnx::text::TokenizerError::None;
      auto adapter = ::nitro::onnx::text::TokenizerAdapter::fromJson(
          readModelBytes(config.tokenizer), &tokenizerError);
      if (adapter == nullptr) {
        if (tokenizerError == ::nitro::onnx::text::TokenizerError::AbiMismatch) {
          throw TextException(TextErrorCode::TokenizerAbiMismatch,
                              "the prebuilt tokenizer library does not match this build");
        }
        throw TextException(TextErrorCode::ModelLoadFailed, "tokenizer.json could not be parsed");
      }

      DependencyParserOptions options;
      options.maxTokens = maxTokens;
      options.maxBatchSize = maxBatchSize;
      options.language = "en";
      engine = DependencyParserEngine::create(loaded.session, std::move(adapter), std::move(labels), options);
#endif
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    {
      std::unique_lock lock(self->mutex_);
      self->engine_ = std::move(engine);
      self->state_ = State::Loaded;
    }
  });
  claim.release();
  return task;
}

bool NitroTextDependencyParser::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<std::vector<DependencyTree>>>> NitroTextDependencyParser::parse(
    const std::vector<std::string>& texts) {
  assertLoaded();
#ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  throw TextException(TextErrorCode::FeatureUnavailable,
                      "tokenizer component is not compiled in; dependency parsing is unavailable");
#else
  // §5.4: text validation runs before the reservation; empty inputs never touch
  // the model, but NOT_LOADED still wins over the empty short-circuit.
  for (size_t i = 0; i < texts.size(); ++i) {
    assertWellFormed(texts[i], ("texts[" + std::to_string(i) + "]").c_str());
  }
  if (texts.empty()) return Promise<std::vector<std::vector<DependencyTree>>>::async([]() {
    return std::vector<std::vector<DependencyTree>>{};
  });

  assertNoRunInFlight();
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<std::vector<DependencyTree>>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextDependencyParser>(shared_from_this()), texts]() {
        RunGuard guard{self->inFlight_};
        std::shared_ptr<DependencyParserEngine> engine;
        {
          std::unique_lock lock(self->mutex_);
          self->assertLoadedUnderLock();
          engine = self->engine_;
        }
        if (engine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "the parser has no engine");
        }

        const auto parsed = engine->parse(texts);
        std::vector<std::vector<DependencyTree>> results;
        results.reserve(parsed.size());
        for (const auto& input : parsed) {
          std::vector<DependencyTree> trees;
          trees.reserve(input.size());
          for (const auto& tree : input) {
            DependencyTree specTree;
            specTree.start = static_cast<double>(tree.start);
            specTree.end = static_cast<double>(tree.end);
            specTree.tokens.reserve(tree.tokens.size());
            for (const auto& token : tree.tokens) {
              DependencyToken specToken;
              specToken.index = static_cast<double>(token.index);
              specToken.text = token.text;
              specToken.start = static_cast<double>(token.start);
              specToken.end = static_cast<double>(token.end);
              specToken.head = static_cast<double>(token.head);
              specToken.deprel = token.deprel;
              if (token.upos.has_value()) specToken.upos = token.upos.value();
              specTree.tokens.push_back(std::move(specToken));
            }
            trees.push_back(std::move(specTree));
          }
          results.push_back(std::move(trees));
        }
        return results;
      });
#endif
}

std::shared_ptr<Promise<void>> NitroTextDependencyParser::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextDependencyParser>(shared_from_this())]() {
        {
          std::unique_lock lock(self->mutex_);
          self->engine_.reset();
        }
        ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
      });
  claim.release();
  return task;
}

std::vector<ExecutionEvidence> NitroTextDependencyParser::executionEvidence() {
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

}
