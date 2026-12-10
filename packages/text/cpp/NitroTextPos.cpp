#include "NitroTextPos.hpp"

#include <algorithm>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "model/ConfigConversion.hpp"
#include "model/IdBatchConversion.hpp"
#include "model/SessionFactory.hpp"
#include "platform/ModelBytes.hpp"
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace margelo::nitro::onnx::text {

using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
using ::nitro::onnx::text::TokenizerError;
#endif

namespace {

struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

// The contract keeps the model's own scheme; the token needs the public tagset.
PosTagset tagsetFromScheme(::nitro::onnx::text::PosScheme scheme) {
  return scheme == ::nitro::onnx::text::PosScheme::Penn ? PosTagset::PENN : PosTagset::UD;
}

}  // namespace

NitroTextPos::NitroTextPos() : HybridObject(TAG) {}
NitroTextPos::~NitroTextPos() = default;

void NitroTextPos::assertLoaded() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextPos::assertLoadedUnderLock() {
  switch (state_) {
    case State::Loaded: return;
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    case State::Unloading:
    case State::Idle:
      throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
  }
}

void NitroTextPos::assertNoRunInFlight() {
  // Admission has to share the state mutex with unload(): checking Loaded and
  // taking the reservation separately lets an unload slip in between, flip the
  // state to Unloading and free the engine under a running task.
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
  if (inFlight_.load() != 0) {
    throw TextException(TextErrorCode::RunInProgress, "another task is still running");
  }
  inFlight_.store(1);
}

std::shared_ptr<Promise<void>> NitroTextPos::load(const TextModelConfig& config) {
  {
    std::unique_lock lock(mutex_);
    if (state_ == State::Loading) {
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    }
    if (state_ == State::Loaded) {
      throw TextException(TextErrorCode::AlreadyLoaded, "already loaded");
    }
    if (state_ == State::Unloading) {
      throw TextException(TextErrorCode::LoadInProgress, "an unload is still in progress");
    }
    state_ = State::Loading;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextPos>(shared_from_this()), config]() {
    std::shared_ptr<::nitro::onnx::text::TextTokenEngine> engine;
    std::vector<std::string> labels;
    PosTagset tagset = PosTagset::UD;
    try {
      // Parsing inside the try: a spec that fails to convert must not leave the
      // object stuck in Loading, where unload() would refuse to run.
      auto nativeConfig = ::nitro::onnx::text::modelConfigFromSpec(config);
      labels = nativeConfig.id2label;
      tagset = tagsetFromScheme(nativeConfig.tagset);
      const auto loaded = ::nitro::onnx::text::loadTextModelSession(config.model);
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
        limit = static_cast<size_t>(config.tokenizer.value().maxTokenLength.value());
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
      self->tagset_ = tagset;
      self->state_ = State::Loaded;
    }
  });
}

bool NitroTextPos::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<std::vector<PosToken>>>> NitroTextPos::tag(
    const std::vector<std::string>& texts) {
  assertLoaded();
  assertNoRunInFlight();

  return Promise<std::vector<std::vector<PosToken>>>::async(
      [self = std::dynamic_pointer_cast<NitroTextPos>(shared_from_this()), texts]() {
        RunGuard guard{self->inFlight_};
        std::shared_ptr<::nitro::onnx::text::TextTokenEngine> engine;
        std::vector<std::string> labels;
        PosTagset tagset;
        {
          std::unique_lock lock(self->mutex_);
          self->assertLoadedUnderLock();
          engine = self->engine_;
          labels = self->labels_;
          tagset = self->tagset_;
        }
        if (engine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "the tagger has no engine");
        }

        // P0 freezes one aggregation for POS: the first valid subword decides
        // the word (§8.6), no averaging and no voting.
        const auto predictions = engine->predict(texts, ::nitro::onnx::text::NerAggregation::First);
        std::vector<std::vector<PosToken>> out;
        out.reserve(predictions.size());
        for (const auto& row : predictions) {
          std::vector<PosToken> tokens;
          tokens.reserve(row.size());
          for (const auto& word : row) {
            const size_t id = static_cast<size_t>(std::max<std::int32_t>(word.labelId, 0));
            PosToken token;
            token.text = word.text;
            token.start = static_cast<double>(word.start);
            token.end = static_cast<double>(word.end);
            token.tag = id < labels.size() ? labels[id] : std::string();
            token.tagset = tagset;
            token.score = static_cast<double>(word.score);
            tokens.push_back(std::move(token));
          }
          out.push_back(std::move(tokens));
        }
        return out;
      });
}


std::shared_ptr<Promise<std::vector<std::vector<PosToken>>>> NitroTextPos::tagIds(const TokenIdBatch& batch) {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer is compiled in; use tag(texts) instead of tagIds()");
#else
  assertLoaded();

  const auto ids = ::nitro::onnx::text::idRowsFromSpec(batch.ids);
  if (ids.empty() || ids.front().empty()) {
    throw TextException(TextErrorCode::InvalidInput, "ids must hold at least one non-empty row");
  }
  if (!batch.texts.has_value() || !batch.wordIds.has_value() || !batch.offsets.has_value()) {
    throw TextException(TextErrorCode::InvalidInput, "tagIds() needs texts, wordIds and offsets: tags are UTF-16 slices");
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
  assertNoRunInFlight();

  return Promise<std::vector<std::vector<PosToken>>>::async(
      [self = std::dynamic_pointer_cast<NitroTextPos>(shared_from_this()), ids, mask, wordIds, offsets, texts]() {
        RunGuard guard{self->inFlight_};
        std::shared_ptr<::nitro::onnx::text::TextTokenEngine> engine;
        std::vector<std::string> labels;
        PosTagset tagset;
        {
          std::unique_lock lock(self->mutex_);
          self->assertLoadedUnderLock();
          engine = self->engine_;
          labels = self->labels_;
          tagset = self->tagset_;
        }
        if (engine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "the tagger has no engine");
        }

        const auto predictions = engine->predictFromIds(ids, mask.has_value() ? &mask.value() : nullptr, wordIds,
                                                        offsets, texts, ::nitro::onnx::text::NerAggregation::First);
        std::vector<std::vector<PosToken>> out;
        out.reserve(predictions.size());
        for (const auto& row : predictions) {
          std::vector<PosToken> tokens;
          tokens.reserve(row.size());
          for (const auto& word : row) {
            const size_t id = static_cast<size_t>(std::max<std::int32_t>(word.labelId, 0));
            PosToken token;
            token.text = word.text;
            token.start = static_cast<double>(word.start);
            token.end = static_cast<double>(word.end);
            token.tag = id < labels.size() ? labels[id] : std::string();
            token.tagset = tagset;
            token.score = static_cast<double>(word.score);
            tokens.push_back(std::move(token));
          }
          out.push_back(std::move(tokens));
        }
        return out;
      });
#endif
}

std::shared_ptr<Promise<void>> NitroTextPos::unload() {
  {
    std::unique_lock lock(mutex_);
    // Checked under the same lock as admission: a run admitted just before this
    // point must make unload fail, not run against a freed engine.
    if (inFlight_.load() != 0) {
      throw TextException(TextErrorCode::UnloadInFlight, "a task is still running");
    }
    if (state_ == State::Idle) {
      return Promise<void>::async([]() {});
    }
    if (state_ == State::Loading) {
      throw TextException(TextErrorCode::UnloadInFlight, "a load is still in progress");
    }
    state_ = State::Unloading;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextPos>(shared_from_this())]() {
    std::unique_lock lock(self->mutex_);
    self->engine_.reset();
    self->labels_.clear();
    self->state_ = State::Idle;
  });
}

}  // namespace margelo::nitro::onnx::text
