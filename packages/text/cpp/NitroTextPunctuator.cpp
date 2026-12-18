#include "NitroTextPunctuator.hpp"

#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "jieba/jieba_adapter.hpp"
#include "jieba/jieba_config.hpp"
#include "model/SessionFactory.hpp"
#include "model/ConfigConversion.hpp"
#include "platform/ModelBytes.hpp"
#include "punctuation/PunctuationEngine.hpp"
#include "punctuation/PunctuationVocab.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::ModelConfig;
using ::nitro::onnx::text::PunctuationEngine;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::TaskKind;
using ::nitro::onnx::text::VocabStatus;

struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

bool isWhitespaceOnly(const std::string& text) {
  for (char c : text) {
    if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') return false;
  }
  return true;
}

// Label order is frozen (§3.15): the contract's class count check compares it
// against the model's own class dimension.
constexpr const char* kLabels[] = {"none", "comma", "period", "question"};

void appendLabels(ModelConfig* config) {
  for (const char* label : kLabels) config->id2label.emplace_back(label);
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

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextPunctuator>(shared_from_this()),
                                   config, maxChars]() {
    std::unique_ptr<PunctuationEngine> engine;
    std::unique_ptr<::nitro::onnx::text::JiebaSegmenter> jieba;
    try {
      // Read on the worker: a missing file has to surface as MODEL_LOAD_FAILED
      // on the promise, not as a bare exception crossing the JSI boundary.
      const std::string vocabBytes = ::nitro::onnx::text::platform::readModelBytes(config.vocab);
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
      jieba = std::make_unique<::nitro::onnx::text::JiebaSegmenter>();
      const auto jiebaStatus = jieba->load(jiebaPaths.dict, jiebaPaths.hmm, jiebaPaths.userDict);
      if (jiebaStatus.status != ::nitro::onnx::text::JiebaStatus::Ok) {
        throw TextException(TextErrorCode::ModelLoadFailed, "jieba dictionaries could not be loaded");
      }

      // By path: no result from this object carries a weight digest, so nothing
      // has to be the buffer that was hashed; ONNX Runtime then resolves an
      // external-data shard next to the `.onnx` itself.
      ModelConfig native;
      native.task = TaskKind::Punctuation;
      native.executionProviders = ::nitro::onnx::text::epPreferencesFromSpec(
          config.executionProviders, config.provider, &native.excludedProviders);
      const auto threads = ::nitro::onnx::text::threadCountsFromSpec(
          config.intraOpThreads, config.interOpThreads);
      native.intraOpThreads = threads.first;
      native.interOpThreads = threads.second;
      const auto loaded = ::nitro::onnx::text::loadTextModelSessionFromFile(config.model, native);
      native.inputIds = config.inputs.inputIds;
      native.attentionMask = config.inputs.attentionMask.value_or("");
      native.typeIds = config.inputs.typeIds.value_or("");
      native.logits = config.outputs.logits;
      native.activation = ::nitro::onnx::text::Activation::None;
      appendLabels(&native);
      engine = PunctuationEngine::create(std::move(loaded), std::move(native), std::move(parsed.vocab),
                                         maxChars);

      std::unique_lock lock(self->mutex_);
      self->engine_ = std::move(engine);
      self->jieba_ = std::move(jieba);
      self->state_ = State::Loaded;
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->engine_.reset();
      self->jieba_.reset();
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
        ::nitro::onnx::text::JiebaSegmenter* jieba = nullptr;
        {
          std::unique_lock lock(self->mutex_);
          engine = self->engine_.get();
          jieba = self->jieba_.get();
        }
        if (engine == nullptr || jieba == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
        }

        const auto output = engine->restore(text, *jieba);
        PunctuationResult result;
        result.text = output.text;
        result.edits.reserve(output.edits.size());
        for (const auto& edit : output.edits) {
          result.edits.push_back(PunctuationEdit{static_cast<double>(edit.position), edit.text});
        }
        return result;
      });
}

std::shared_ptr<Promise<void>> NitroTextPunctuator::unload() {
  if (!::nitro::onnx::text::beginUnload(mutex_, state_, inFlight_)) {
    return Promise<void>::async([]() {});
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextPunctuator>(shared_from_this())]() {
    {
      std::unique_lock lock(self->mutex_);
      self->engine_.reset();
      self->jieba_.reset();
    }
    ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
  });
}

}  // namespace margelo::nitro::onnx::text
