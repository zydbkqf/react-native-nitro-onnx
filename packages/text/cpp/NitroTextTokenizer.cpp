#include "NitroTextTokenizer.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <exception>
#include <utility>

#include <NitroModules/ArrayBuffer.hpp>
#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "platform/ModelBytes.hpp"
#include "tokenizer/tokenizer_adapter.hpp"

// The pod/Gradle builds define this when the JIEBA component is compiled in; a
// build without it keeps segment() as a FEATURE_UNAVAILABLE rejection.
#ifndef NITRO_ONNX_TEXT_HAS_JIEBA
#define NITRO_ONNX_TEXT_HAS_JIEBA 0
#endif
// Included regardless of the flag: the member holds a unique_ptr, so its
// destructor needs the complete type even when segment() is not compiled in.
#include "jieba/jieba_adapter.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::TokenizedSequence;
using ::nitro::onnx::text::TokenizerError;

std::exception_ptr fail(TextErrorCode code, const std::string& detail) {
  return std::make_exception_ptr(TextException(code, detail));
}

TextErrorCode mapTokenizerError(TokenizerError error) {
  switch (error) {
    case TokenizerError::None: return TextErrorCode::InvalidInput;
    case TokenizerError::InvalidJson: return TextErrorCode::ModelLoadFailed;
    case TokenizerError::InvalidUtf8Input: return TextErrorCode::InvalidUnicodeInput;
    case TokenizerError::EncodeFailed: return TextErrorCode::InferenceFailed;
    case TokenizerError::OffsetUnavailable: return TextErrorCode::TokenizerOffsetUnavailable;
    case TokenizerError::DecodeFailed: return TextErrorCode::InvalidInput;
  }
  return TextErrorCode::InferenceFailed;
}


// Builds the all-padded EncodedBatch of design §5. Padding happens whenever a
// row is shorter than the batch maximum, and that is the only moment a pad id
// is needed (errata: the tokenizer does not report one, so it must be explicit).
EncodedBatch buildBatch(const std::vector<TokenizedSequence>& sequences, bool emitTypeIds, bool includeTokens,
                        std::optional<int32_t> padTokenId) {
  const size_t batchSize = sequences.size();
  size_t sequenceLength = 0;
  for (const auto& sequence : sequences) {
    sequenceLength = std::max(sequenceLength, sequence.ids.size());
  }

  bool needsPadding = false;
  for (const auto& sequence : sequences) {
    if (sequence.ids.size() != sequenceLength) {
      needsPadding = true;
      break;
    }
  }
  if (needsPadding && !padTokenId.has_value()) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "padding.tokenId is required when the batch pads: the tokenizer reports no pad token");
  }
  const int32_t padId = padTokenId.value_or(0);

  const size_t cells = batchSize * sequenceLength;

  auto ids = ArrayBuffer::allocate(cells * sizeof(int32_t));
  auto mask = ArrayBuffer::allocate(cells * sizeof(uint8_t));
  auto offsets = ArrayBuffer::allocate(cells * 2 * sizeof(int32_t));
  auto wordIds = ArrayBuffer::allocate(cells * sizeof(int32_t));
  auto specials = ArrayBuffer::allocate(cells * sizeof(uint8_t));
  auto lengths = ArrayBuffer::allocate(batchSize * sizeof(int32_t));
  std::optional<std::shared_ptr<ArrayBuffer>> typeIds;
  if (emitTypeIds) {
    typeIds = ArrayBuffer::allocate(cells * sizeof(int32_t));
  }

  int32_t* idsData = reinterpret_cast<int32_t*>(ids->data());
  uint8_t* maskData = reinterpret_cast<uint8_t*>(mask->data());
  int32_t* offsetsData = reinterpret_cast<int32_t*>(offsets->data());
  int32_t* wordIdsData = reinterpret_cast<int32_t*>(wordIds->data());
  uint8_t* specialData = reinterpret_cast<uint8_t*>(specials->data());
  int32_t* lengthsData = reinterpret_cast<int32_t*>(lengths->data());
  int32_t* typeIdsData = typeIds.has_value() ? reinterpret_cast<int32_t*>(typeIds->get()->data()) : nullptr;

  // Padding: id = pad, mask 0, offsets [-1,-1], wordId -1, special 0, token "".
  for (size_t cell = 0; cell < cells; cell++) {
    idsData[cell] = padId;
    maskData[cell] = 0;
    offsetsData[2 * cell] = -1;
    offsetsData[2 * cell + 1] = -1;
    wordIdsData[cell] = -1;
    specialData[cell] = 0;
    if (typeIdsData != nullptr) {
      typeIdsData[cell] = 0;
    }
  }

  std::vector<std::string> tokens;
  if (includeTokens) {
    tokens.resize(cells);
  }

  for (size_t row = 0; row < batchSize; row++) {
    const auto& sequence = sequences[row];
    const size_t base = row * sequenceLength;
    lengthsData[row] = static_cast<int32_t>(sequence.ids.size());
    for (size_t column = 0; column < sequence.ids.size(); column++) {
      const size_t cell = base + column;
      idsData[cell] = sequence.ids[column];
      maskData[cell] = 1;
      offsetsData[2 * cell] = sequence.offsets[column].start;
      offsetsData[2 * cell + 1] = sequence.offsets[column].end;
      wordIdsData[cell] = sequence.wordIds[column];
      specialData[cell] = sequence.specialMask[column];
      if (includeTokens) {
        tokens[cell] = sequence.tokens[column];
      }
    }
  }

  EncodedBatch batch;
  batch.inputIds = ids;
  batch.attentionMask = mask;
  batch.typeIds = typeIds;
  batch.tokens = includeTokens ? std::optional<std::vector<std::string>>(std::move(tokens)) : std::nullopt;
  batch.offsets = offsets;
  batch.wordIds = wordIds;
  batch.specialTokensMask = specials;
  batch.lengths = lengths;
  batch.batchSize = static_cast<double>(batchSize);
  batch.sequenceLength = static_cast<double>(sequenceLength);
  return batch;
}

// Decrements the in-flight count on every exit path, including a thrown error.
struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

}  // namespace

NitroTextTokenizer::NitroTextTokenizer() : HybridObject(TAG) {}

NitroTextTokenizer::~NitroTextTokenizer() = default;

void NitroTextTokenizer::assertLoaded() {
  std::unique_lock lock(mutex_);
  switch (state_) {
    case State::Loaded:
      return;
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    case State::Unloading:
    case State::Idle:
      throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
  }
}

void NitroTextTokenizer::assertNoRunInFlight() {
  // Admission has to share the state mutex with unload(): checking Loaded and
  // taking the reservation separately lets an unload slip in between, flip the
  // state to Unloading and free the adapter under a running task.
  std::unique_lock lock(mutex_);
  switch (state_) {
    case State::Loaded:
      break;
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    case State::Unloading:
    case State::Idle:
      throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
  }
  if (inFlight_.load() != 0) {
    throw TextException(TextErrorCode::RunInProgress, "another task is still running");
  }
  inFlight_.store(1);
}

std::shared_ptr<Promise<void>> NitroTextTokenizer::load(const TextTokenizerConfig& config) {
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

  const bool addSpecialTokens = config.addSpecialTokens.value_or(true);
  const bool emitTypeIds = config.typeIds.has_value() && config.typeIds.value() == TypeIdsMode::ZEROS;
  const bool truncate = config.truncation.has_value() && config.truncation.value() == Truncation::LONGEST;
  // `maxTokenLength` caps this tokenizer's own encode(); the model's limit is a
  // separate concept and never reaches here (design §6.2.1).
  const std::optional<double> maxTokenLength = config.maxTokenLength;
  if (maxTokenLength.has_value() && (!std::isfinite(maxTokenLength.value()) || maxTokenLength.value() <= 0)) {
    std::unique_lock lock(mutex_);
    state_ = State::Idle;
    throw TextException(TextErrorCode::ConfigInvalid, "maxTokenLength must be a positive integer");
  }
  const std::optional<int32_t> padTokenId =
      config.padding.tokenId.has_value() ? std::optional<int32_t>(static_cast<int32_t>(config.padding.tokenId.value()))
                                         : std::nullopt;

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextTokenizer>(shared_from_this()),
                               path = config.tokenizer, addSpecialTokens, emitTypeIds, truncate, maxTokenLength,
                               padTokenId, jiebaConfig = config.jieba]() mutable {
    ::nitro::onnx::text::AdapterPtr adapter;
    try {
      adapter = ::nitro::onnx::text::TokenizerAdapter::fromJson(::nitro::onnx::text::platform::readModelBytes(path));
      if (adapter == nullptr) {
        throw TextException(TextErrorCode::ModelLoadFailed, "tokenizer.json could not be parsed");
      }
      if (truncate && maxTokenLength.has_value()) {
        const size_t limit = static_cast<size_t>(maxTokenLength.value());
        const TokenizerError error = adapter->setTruncation(limit);
        if (error != TokenizerError::None) {
          throw TextException(mapTokenizerError(error), "truncation could not be configured");
        }
      }
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    std::unique_lock lock(self->mutex_);
    self->adapter_ = std::move(adapter);
    self->addSpecialTokens_ = addSpecialTokens;
    self->emitTypeIds_ = emitTypeIds;
    self->padTokenId_ = padTokenId;
    self->rejectOverlong_ = !truncate && maxTokenLength.has_value();
    self->truncateLimit_ = (truncate && maxTokenLength.has_value()) ? static_cast<size_t>(maxTokenLength.value()) : 0;
    self->jiebaConfig_ = std::move(jiebaConfig);
    self->jieba_.reset();
    self->state_ = State::Loaded;
  });
}

bool NitroTextTokenizer::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<EncodedBatch>> NitroTextTokenizer::encode(const std::vector<std::string>& texts,
                                                                   const std::optional<EncodeOptions>& options) {
  assertLoaded();
  assertNoRunInFlight();

  const bool includeTokens = options.has_value() && options->includeTokens.value_or(false);

  return Promise<EncodedBatch>::async([self = std::dynamic_pointer_cast<NitroTextTokenizer>(shared_from_this()), texts,
                                       includeTokens]() {
    RunGuard guard{self->inFlight_};

    bool addSpecialTokens;
    bool emitTypeIds;
    bool rejectOverlong;
    size_t limit;
    std::optional<int32_t> padTokenId;
    {
      std::unique_lock lock(self->mutex_);
      if (self->adapter_ == nullptr) {
        throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
      }
      addSpecialTokens = self->addSpecialTokens_;
      emitTypeIds = self->emitTypeIds_;
      rejectOverlong = self->rejectOverlong_;
      limit = self->truncateLimit_;
      padTokenId = self->padTokenId_;
    }

    std::vector<TokenizedSequence> sequences;
    sequences.reserve(texts.size());
    for (size_t i = 0; i < texts.size(); i++) {
      TokenizedSequence sequence;
      const TokenizerError error = self->adapter_->encode(texts[i], addSpecialTokens, sequence);
      if (error != TokenizerError::None) {
        throw TextException(mapTokenizerError(error), "encode failed at sample " + std::to_string(i));
      }
      // `truncation: 'none'` rejects the whole batch rather than trimming it;
      // `'longest'` already trimmed inside the engine (design §8.11).
      if (rejectOverlong && limit > 0 && sequence.ids.size() > limit) {
        throw TextException(TextErrorCode::InputTooLong, "sample " + std::to_string(i));
      }
      sequences.push_back(std::move(sequence));
    }

    return buildBatch(sequences, emitTypeIds, includeTokens, padTokenId);
  });
}

std::shared_ptr<Promise<std::vector<std::string>>> NitroTextTokenizer::decode(const DecodeInput& batch,
                                                                              const std::optional<DecodeOptions>& options) {
  assertLoaded();
  assertNoRunInFlight();

  const double rawBatchSize = batch.batchSize;
  const double rawSequenceLength = batch.sequenceLength;
  // `floor(Infinity) == Infinity`, so the integral check alone would let an
  // infinite value through and make the cast undefined behaviour.
  const size_t maxCount = static_cast<size_t>(std::numeric_limits<std::int32_t>::max());
  if (!std::isfinite(rawBatchSize) || !std::isfinite(rawSequenceLength) || rawBatchSize < 0 ||
      rawSequenceLength < 0 || std::floor(rawBatchSize) != rawBatchSize ||
      std::floor(rawSequenceLength) != rawSequenceLength || rawBatchSize > static_cast<double>(maxCount) ||
      rawSequenceLength > static_cast<double>(maxCount)) {
    inFlight_.fetch_sub(1);
    throw TextException(TextErrorCode::InvalidInput,
                        "batchSize and sequenceLength must be integers in [0, 2147483647]");
  }
  const size_t batchSize = static_cast<size_t>(rawBatchSize);
  const size_t sequenceLength = static_cast<size_t>(rawSequenceLength);
  if (batchSize == 0 || sequenceLength == 0) {
    inFlight_.fetch_sub(1);
    throw TextException(TextErrorCode::InvalidInput, "batchSize and sequenceLength must be at least 1");
  }

  // Shape checks happen before the thread hop: a mismatched buffer is a caller
  // bug, and the message should name the buffer (design §8.10.1). The product
  // is validated to fit size_t before it is multiplied.
  if (sequenceLength != 0 && batchSize > std::numeric_limits<size_t>::max() / sequenceLength) {
    inFlight_.fetch_sub(1);
    throw TextException(TextErrorCode::InvalidInput, "batchSize * sequenceLength overflows");
  }
  const size_t pairs = batchSize * sequenceLength;
  if (pairs > std::numeric_limits<size_t>::max() / sizeof(int32_t)) {
    inFlight_.fetch_sub(1);
    throw TextException(TextErrorCode::InvalidInput, "batchSize * sequenceLength overflows");
  }
  const size_t expectedIdsBytes = pairs * sizeof(int32_t);
  const size_t expectedLengthsBytes = batchSize * sizeof(int32_t);
  if (batch.inputIds == nullptr || batch.inputIds->size() != expectedIdsBytes) {
    inFlight_.fetch_sub(1);
    throw TextException(TextErrorCode::InvalidInput, "inputIds length does not match batchSize * sequenceLength");
  }
  if (batch.lengths == nullptr || batch.lengths->size() != expectedLengthsBytes) {
    inFlight_.fetch_sub(1);
    throw TextException(TextErrorCode::InvalidInput, "lengths length does not match batchSize");
  }
  // Every row length indexes into the ids rectangle; a value past the width
  // would walk off the buffer inside the adapter.
  const std::int32_t* rowLengths = reinterpret_cast<const std::int32_t*>(batch.lengths->data());
  for (size_t row = 0; row < batchSize; ++row) {
    if (rowLengths[row] < 0 || static_cast<size_t>(rowLengths[row]) > sequenceLength) {
      inFlight_.fetch_sub(1);
      throw TextException(TextErrorCode::InvalidInput,
                          "lengths[" + std::to_string(row) + "] is outside [0, sequenceLength]");
    }
  }

  const bool skipSpecialTokens = !options.has_value() || options->skipSpecialTokens.value_or(true);

  auto inputIds = batch.inputIds;
  auto lengths = batch.lengths;

  return Promise<std::vector<std::string>>::async(
      [self = std::dynamic_pointer_cast<NitroTextTokenizer>(shared_from_this()), inputIds, lengths, batchSize,
       sequenceLength, skipSpecialTokens]() {
        RunGuard guard{self->inFlight_};

        ::nitro::onnx::text::AdapterPtr* adapterPtr;
        {
          std::unique_lock lock(self->mutex_);
          if (self->adapter_ == nullptr) {
            throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
          }
          adapterPtr = &self->adapter_;
        }

        const int32_t* idsBase = reinterpret_cast<const int32_t*>(inputIds->data());
        const int32_t* lengthsBase = reinterpret_cast<const int32_t*>(lengths->data());

        std::vector<std::string> out;
        out.reserve(batchSize);
        for (size_t row = 0; row < batchSize; row++) {
          const int32_t length = lengthsBase[row];
          if (length < 0 || static_cast<size_t>(length) > sequenceLength) {
            throw TextException(TextErrorCode::InvalidInput, "lengths[" + std::to_string(row) +
                                                                 "] exceeds sequenceLength");
          }
          std::vector<int32_t> ids(idsBase + row * sequenceLength, idsBase + row * sequenceLength + length);
          std::string text;
          const TokenizerError error = (*adapterPtr)->decode(ids, skipSpecialTokens, text);
          if (error != TokenizerError::None) {
            throw TextException(mapTokenizerError(error), "decode failed at sample " + std::to_string(row));
          }
          out.push_back(std::move(text));
        }
        return out;
      });
}

std::shared_ptr<Promise<std::vector<std::vector<PosToken>>>> NitroTextTokenizer::segment(
    const std::vector<std::string>& texts, const std::optional<SegmentOptions>& options) {
#if !NITRO_ONNX_TEXT_HAS_JIEBA
  (void)texts;
  (void)options;
  // A missing capability is reported as an error, never a fallback (§8.0.1).
  return Promise<std::vector<std::vector<PosToken>>>::rejected(
      fail(TextErrorCode::FeatureUnavailable, "this build has no JIEBA component"));
#else
  assertLoaded();
  assertNoRunInFlight();

  if (texts.empty()) {
    inFlight_.fetch_sub(1);
    throw TextException(TextErrorCode::InvalidInput, "texts must not be empty");
  }
  const bool hmm = !options.has_value() || options->hmm.value_or(true);

  return Promise<std::vector<std::vector<PosToken>>>::async(
      [self = std::dynamic_pointer_cast<NitroTextTokenizer>(shared_from_this()), texts, hmm]() {
        RunGuard guard{self->inFlight_};

        ::nitro::onnx::text::JiebaSegmenter* segmenter = nullptr;
        {
          std::unique_lock lock(self->mutex_);
          if (self->jieba_ == nullptr) {
            if (!self->jiebaConfig_.has_value()) {
              throw TextException(TextErrorCode::ConfigInvalid,
                                  "segment() needs config.jieba: the dictionaries are not bundled by default");
            }
            auto created = std::make_unique<::nitro::onnx::text::JiebaSegmenter>();
            std::string dictPath = ::nitro::onnx::text::platform::resolveModelPath(self->jiebaConfig_->dict);
            std::string hmmPath = ::nitro::onnx::text::platform::resolveModelPath(self->jiebaConfig_->hmm);
            std::string userDictPath =
                self->jiebaConfig_->userDict.has_value() ? ::nitro::onnx::text::platform::resolveModelPath(self->jiebaConfig_->userDict.value())
                                                         : std::string();
            const ::nitro::onnx::text::JiebaResult loaded = created->load(dictPath, hmmPath, userDictPath);
            if (loaded.status != ::nitro::onnx::text::JiebaStatus::Ok) {
              throw TextException(TextErrorCode::ConfigInvalid,
                                  std::string("jieba dictionaries could not be loaded (status ") +
                                      std::to_string(static_cast<int>(loaded.status)) + ")");
            }
            self->jieba_ = std::move(created);
          }
          segmenter = self->jieba_.get();
        }

        std::vector<std::vector<PosToken>> out;
        out.reserve(texts.size());
        for (size_t i = 0; i < texts.size(); i++) {
          const ::nitro::onnx::text::JiebaResult result = segmenter->segment(texts[i], hmm);
          switch (result.status) {
            case ::nitro::onnx::text::JiebaStatus::Ok:
              break;
            case ::nitro::onnx::text::JiebaStatus::InvalidUtf8Input:
              throw TextException(TextErrorCode::InvalidUnicodeInput,
                                  "segment failed at sample " + std::to_string(i));
            case ::nitro::onnx::text::JiebaStatus::OffsetMismatch:
              throw TextException(TextErrorCode::TokenizerOffsetUnavailable,
                                  "segment produced spans that do not match the input at sample " +
                                      std::to_string(i));
            default:
              throw TextException(TextErrorCode::ConfigInvalid,
                                  "jieba dictionaries became unreadable at sample " + std::to_string(i));
          }

          std::vector<PosToken> tokens;
          tokens.reserve(result.tokens.size());
          for (const auto& token : result.tokens) {
            PosToken entry;
            entry.text = token.text;
            entry.start = token.span.start;
            entry.end = token.span.end;
            entry.tag = token.tag;
            entry.tagset = PosTagset::ICTCLAS;
            tokens.push_back(std::move(entry));
          }
          out.push_back(std::move(tokens));
        }
        return out;
      });
#endif
}

std::shared_ptr<Promise<void>> NitroTextTokenizer::unload() {
  {
    std::unique_lock lock(mutex_);
    // Checked under the same lock as admission: a run admitted just before this
    // point must make unload fail, or the worker would keep using adapter_.
    if (inFlight_.load() != 0) {
      throw TextException(TextErrorCode::UnloadInFlight, "a task is still running");
    }
    if (state_ == State::Loading || state_ == State::Unloading) {
      throw TextException(TextErrorCode::LoadInProgress, "a load or unload is still in progress");
    }
    if (state_ == State::Idle) {
      // Nothing to tear down; resolving matches the "no-op" contract.
      return Promise<void>::resolved();
    }
    state_ = State::Unloading;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextTokenizer>(shared_from_this())]() {
    std::unique_lock lock(self->mutex_);
    self->adapter_.reset();
    self->jieba_.reset();
    self->jiebaConfig_.reset();
    self->state_ = State::Idle;
  });
}

}  // namespace margelo::nitro::onnx::text
