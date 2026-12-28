#include "TextModelEngines.hpp"

#include <algorithm>
#include <utility>

#include "PoolingEngine.hpp"
#include "base/utf8_offset.hpp"
#include "SessionFeeder.hpp"
#include "TextBatchBuilder.hpp"
#include "WordId.hpp"
#include "tokenizer/tokenizer_adapter.hpp"
#include "TextErrors.hpp"
#include "model/CoreErrorMapping.hpp"
#include "model/CheckedSize.hpp"

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;

namespace {


const core::Tensor& selectOutput(const std::vector<core::Tensor>& outputs,
                                 const std::vector<core::TensorInfo>& metadata, const std::string& name) {
  for (size_t i = 0; i < metadata.size() && i < outputs.size(); ++i) {
    if (metadata[i].name == name) return outputs[i];
  }
  throw TextException(TextErrorCode::InferenceFailed, "the session did not return output '" + name + "'");
}

std::vector<std::string> inputNames(const ModelContract& contract) {
  std::vector<std::string> names{contract.inputIds};
  if (!contract.attentionMask.empty()) names.push_back(contract.attentionMask);
  if (!contract.typeIds.empty()) names.push_back(contract.typeIds);
  return names;
}

// A run failure is mapped from the core taxonomy (see CoreErrorMapping.hpp);
// the detail is whatever the runtime said, the only place that names the failing
// node.
[[noreturn]] void runFailed(const core::NativeError& error) {
  throwCoreRunError(error);
}

// TextBatchBuilder writes `config.padTokenId` straight into the id tensor, so
// its range is only checkable once the tokenizer is loaded.
void checkPaddingToken(const AdapterPtr& adapter, const ModelConfig& config) {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  if (adapter != nullptr) validatePaddingTokenId(config, adapter->vocabSize());
#else
  (void)adapter;
  (void)config;
#endif
}

}  // namespace

// ---------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------

TextEncoderEngine::TextEncoderEngine(std::shared_ptr<ns::NativeSession> session,
                                     AdapterPtr adapter, ModelContract contract,
                                     ModelConfig config)
    : session_(std::move(session)),
      adapter_(std::move(adapter)),
      contract_(std::move(contract)),
      config_(std::move(config)) {
  checkPaddingToken(adapter_, config_);
}

std::shared_ptr<TextEncoderEngine> TextEncoderEngine::create(
    std::shared_ptr<ns::NativeSession> session, AdapterPtr adapter, ModelContract contract,
    ModelConfig config) {
  auto engine = std::shared_ptr<TextEncoderEngine>(
      new TextEncoderEngine(std::move(session), std::move(adapter), std::move(contract), std::move(config)));
  // The hidden size is fixed by metadata for a static model; a symbolic one is
  // only known after the first run, and both paths agree on this check.
  return engine;
}

EmbeddingOutput TextEncoderEngine::encode(const std::vector<std::string>& texts, const std::string& prefix) {
  return runBatch(texts, prefix);
}

EmbeddingOutput TextEncoderEngine::encodeIds(const std::vector<std::vector<std::int32_t>>& ids,
                                             const std::vector<std::vector<std::uint8_t>>* attentionMask) {
  return runRectangle(buildBatchFromIds(contract_, ids, attentionMask, config_.padTokenId, config_.hasPadToken, !contract_.typeIds.empty()));
}

EmbeddingOutput TextEncoderEngine::runBatch(const std::vector<std::string>& texts, const std::string& prefix) {
#ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  throw TextException(TextErrorCode::UnsupportedTask, "tokenizer component is not compiled in; use encodeIds()");
#else
  const TextBatch batch = buildTextBatch(*adapter_, contract_, texts, prefix, config_.padTokenId,
                                         config_.hasPadToken, !contract_.typeIds.empty());
  return runRectangle(batch);
#endif
}

EmbeddingOutput TextEncoderEngine::runRectangle(const TextBatch& batch) {
  SessionFeeder feeder(batch, contract_);

  const auto result = session_->run(inputNames(contract_), feeder.views(), {});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    runFailed(*error);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  if (outputs.empty()) {
    throw TextException(TextErrorCode::InferenceFailed, "the session returned no output");
  }

  EmbeddingOutput out;
  out.count = batch.textCount;

  // A model that hands back a sentence vector directly needs no pooling; the
  // token path is the one that has to be reduced.
  if (!contract_.tokenEmbeddings.empty() && contract_.pooling != Pooling::None) {
    const core::Tensor& hidden = selectOutput(outputs, session_->outputs(), contract_.tokenEmbeddings);
    const std::vector<std::int64_t>& shape = hidden.shape();
    if (shape.size() != 3) {
      throw TextException(TextErrorCode::InferenceFailed, "token embeddings are not rank 3");
    }
    const size_t rows = static_cast<size_t>(shape[0]);
    const size_t sequence = static_cast<size_t>(shape[1]);
    const size_t dim = static_cast<size_t>(shape[2]);
    if (hidden.byteSize() !=
        checkedTensorBytes("token embeddings", checkedProduct("token embeddings", rows, sequence,
                                                             TextErrorCode::InferenceFailed),
                           dim, sizeof(float), TextErrorCode::InferenceFailed)) {
      throw TextException(TextErrorCode::InferenceFailed, "token embeddings disagree with their shape");
    }
    if (rows != batch.batchSize || sequence != batch.sequenceLength) {
      throw TextException(TextErrorCode::InferenceFailed, "token embeddings do not match the batch rectangle");
    }
    if (dimension_ == 0) dimension_ = dim;
    if (dimension_ != dim) {
      throw TextException(TextErrorCode::InferenceFailed, "the model changed its hidden size between runs");
    }
    out.dimension = dim;
    out.values = poolSequences(static_cast<const float*>(hidden.data()), rows, sequence, dim, batch.mask.data(),
                               contract_.pooling);
  } else {
    const core::Tensor& pooled = selectOutput(outputs, session_->outputs(), contract_.pooledEmbedding);
    const std::vector<std::int64_t>& shape = pooled.shape();
    if (shape.size() != 2) {
      throw TextException(TextErrorCode::InferenceFailed, "pooled embedding is not rank 2");
    }
    const size_t rows = static_cast<size_t>(shape[0]);
    const size_t dim = static_cast<size_t>(shape[1]);
    if (pooled.byteSize() !=
        checkedTensorBytes("pooled embedding", rows, dim, sizeof(float), TextErrorCode::InferenceFailed)) {
      throw TextException(TextErrorCode::InferenceFailed, "pooled embedding disagrees with its shape");
    }
    if (rows != batch.batchSize) {
      throw TextException(TextErrorCode::InferenceFailed, "pooled embedding does not match the batch");
    }
    if (dimension_ == 0) dimension_ = dim;
    if (dimension_ != dim) {
      throw TextException(TextErrorCode::InferenceFailed, "the model changed its hidden size between runs");
    }
    out.dimension = dim;
    const float* data = static_cast<const float*>(pooled.data());
    out.values.assign(data, data + rows * dim);
    // Drop the pad rows of a fixed batch before returning to the caller.
    out.values.resize(batch.textCount * dim);
  }

  if (contract_.normalize) {
    for (size_t row = 0; row < out.count; ++row) {
      normalizeL2(out.values.data() + row * out.dimension, out.dimension);
    }
  }
  return out;
}

double TextEncoderEngine::similarity(const std::string& a, const std::string& b, const std::string& prefixA,
                                     const std::string& prefixB) {
#ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  // Without an adapter there is no way to turn two strings into ids.
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer component is not compiled in; encodeIds() takes ids instead");
#else
  if (!similarityBatchAllowed(contract_)) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "a fixed batch of " + std::to_string(contract_.fixedBatch) +
                            " cannot score two texts together; similarity() needs a dynamic or batch-2 model");
  }
  // Two rows, two prefixes: the batch builder takes one prefix, so the rows are
  // built here and the shared path runs on the already-prefixed strings.
  const std::string rowA = prefixA.empty() ? a : prefixA + a;
  const std::string rowB = prefixB.empty() ? b : prefixB + b;

  TextBatch batch = buildTextBatch(*adapter_, contract_, {rowA, rowB}, std::string(), config_.padTokenId,
                                   config_.hasPadToken, !contract_.typeIds.empty());

  // Encode again without the prefix pass so the ids stay consistent with the
  // prefixed strings; buildTextBatch() already produced them.
  SessionFeeder feeder(batch, contract_);
  const auto result = session_->run(inputNames(contract_), feeder.views(), {});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    runFailed(*error);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  if (outputs.empty()) {
    throw TextException(TextErrorCode::InferenceFailed, "the session returned no output");
  }

  std::vector<float> pooled;
  size_t dim = 0;
  if (!contract_.tokenEmbeddings.empty() && contract_.pooling != Pooling::None) {
    const core::Tensor& hidden = selectOutput(outputs, session_->outputs(), contract_.tokenEmbeddings);
    const std::vector<std::int64_t>& shape = hidden.shape();
    if (shape.size() != 3) {
      throw TextException(TextErrorCode::InferenceFailed, "token embeddings are not rank 3");
    }
    const size_t rows = static_cast<size_t>(shape[0]);
    const size_t sequence = static_cast<size_t>(shape[1]);
    dim = static_cast<size_t>(shape[2]);
    pooled = poolSequences(static_cast<const float*>(hidden.data()), rows, sequence, dim, batch.mask.data(),
                           contract_.pooling);
  } else {
    const core::Tensor& pooledOutput = selectOutput(outputs, session_->outputs(), contract_.pooledEmbedding);
    const std::vector<std::int64_t>& shape = pooledOutput.shape();
    if (shape.size() != 2) {
      throw TextException(TextErrorCode::InferenceFailed, "pooled embedding is not rank 2");
    }
    dim = static_cast<size_t>(shape[1]);
    pooled.assign(static_cast<const float*>(pooledOutput.data()),
                  static_cast<const float*>(pooledOutput.data()) + static_cast<size_t>(shape[0]) * dim);
  }
  if (pooled.size() < 2 * dim) {
    throw TextException(TextErrorCode::InferenceFailed, "the model did not return both rows");
  }
  if (contract_.normalize) {
    normalizeL2(pooled.data(), dim);
    normalizeL2(pooled.data() + dim, dim);
  }
  return cosineSimilarity(pooled.data(), pooled.data() + dim, dim);
#endif
}

// ---------------------------------------------------------------------------
// Classifier
// ---------------------------------------------------------------------------

TextClassifierEngine::TextClassifierEngine(std::shared_ptr<ns::NativeSession> session,
                                          AdapterPtr adapter, ModelContract contract,
                                          ModelConfig config)
    : session_(std::move(session)),
      adapter_(std::move(adapter)),
      contract_(std::move(contract)),
      config_(std::move(config)) {
  checkPaddingToken(adapter_, config_);
}

std::shared_ptr<TextClassifierEngine> TextClassifierEngine::create(std::shared_ptr<ns::NativeSession> session,
                                                                  AdapterPtr adapter,
                                                                  ModelContract contract, ModelConfig config) {
  return std::shared_ptr<TextClassifierEngine>(
      new TextClassifierEngine(std::move(session), std::move(adapter), std::move(contract), std::move(config)));
}

ClassifyOutcome TextClassifierEngine::classify(const std::vector<std::string>& texts, size_t topK, bool all) {
#ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  throw TextException(TextErrorCode::UnsupportedTask, "tokenizer component is not compiled in; use classifyIds()");
#else
  const TextBatch batch = buildTextBatch(*adapter_, contract_, texts, std::string(), config_.padTokenId,
                                         config_.hasPadToken, !contract_.typeIds.empty());
  return applyBatch(batch, topK, all);
#endif
}

ClassifyOutcome TextClassifierEngine::classifyIds(const std::vector<std::vector<std::int32_t>>& ids,
                                                 const std::vector<std::vector<std::uint8_t>>* attentionMask,
                                                 size_t topK, bool all) {
  return applyBatch(buildBatchFromIds(contract_, ids, attentionMask, config_.padTokenId, config_.hasPadToken, !contract_.typeIds.empty()), topK, all);
}

ClassifyOutcome TextClassifierEngine::applyBatch(const TextBatch& batch, size_t topK, bool all) {
  SessionFeeder feeder(batch, contract_);

  const auto result = session_->run(inputNames(contract_), feeder.views(), {});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    runFailed(*error);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  const core::Tensor& logits = selectOutput(outputs, session_->outputs(), contract_.logits);
  const std::vector<std::int64_t>& shape = logits.shape();
  if (shape.size() != 2) {
    throw TextException(TextErrorCode::InferenceFailed, "classification logits are not rank 2");
  }
  const size_t rows = static_cast<size_t>(shape[0]);
  const size_t classes = static_cast<size_t>(shape[1]);
  if (logits.byteSize() !=
      checkedTensorBytes("classification logits", rows, classes, sizeof(float), TextErrorCode::InferenceFailed)) {
    throw TextException(TextErrorCode::InferenceFailed, "logits disagree with their shape");
  }
  if (!contract_.id2label.empty() && contract_.id2label.size() != classes) {
    throw TextException(TextErrorCode::ModelContractMismatch, "the model changed its class count between runs");
  }

  const float* data = static_cast<const float*>(logits.data());
  requireFinite(data, rows * classes, "classification logits");

  ClassifyOutcome out;
  out.isProbability = contract_.activation != Activation::None;
  out.rows.reserve(batch.textCount);

  const size_t keep = classifierKeep(classes, topK, all);
  for (size_t row = 0; row < batch.textCount; ++row) {
    const std::vector<float> scores = activate(data + row * classes, classes, contract_.activation);
    requireFinite(scores.data(), classes, "classification scores");
    out.rows.push_back(rankClassifyRow(scores, keep));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Token classification (ner / pos)
// ---------------------------------------------------------------------------

namespace {

struct WordRun {
  std::int32_t wordId = -1;
  size_t first = 0;
  size_t last = 0;
  size_t count = 0;
};

#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
[[noreturn]] void tokenizerFailed(TokenizerError error, const char* stage) {
  if (error == TokenizerError::InvalidUtf8Input) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }
  throw TextException(TextErrorCode::InferenceFailed, std::string("tokenizer could not encode the text (") + stage + ")");
}
#endif

}  // namespace

TextTokenEngine::TextTokenEngine(std::shared_ptr<ns::NativeSession> session,
                                 AdapterPtr adapter, ModelContract contract, ModelConfig config,
                                 size_t truncationLimit)
    : session_(std::move(session)),
      adapter_(std::move(adapter)),
      contract_(std::move(contract)),
      config_(std::move(config)),
      truncationLimit_(truncationLimit) {}

std::shared_ptr<TextTokenEngine> TextTokenEngine::create(std::shared_ptr<ns::NativeSession> session,
                                                         AdapterPtr adapter,
                                                         ModelContract contract, ModelConfig config,
                                                         size_t truncationLimit) {
  return std::shared_ptr<TextTokenEngine>(new TextTokenEngine(std::move(session), std::move(adapter),
                                                             std::move(contract), std::move(config), truncationLimit));
}

#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
TokenizedSequence TextTokenEngine::encodeFull(const std::string& text) {
  // Truncation off: only an untruncated pass can tell whether a word lost
  // subwords to the window (§4.3).
  if (adapter_->setTruncation(0) != TokenizerError::None) {
    throw TextException(TextErrorCode::ConfigInvalid, "truncation could not be disabled for the completeness pass");
  }
  TokenizedSequence sequence;
  if (const auto error = adapter_->encode(text, true, sequence); error != TokenizerError::None) {
    tokenizerFailed(error, "completeness pass");
  }
  return sequence;
}

TokenizedSequence TextTokenEngine::encodeWindow(const std::string& text) {
  if (adapter_->setTruncation(truncationLimit_) != TokenizerError::None) {
    throw TextException(TextErrorCode::ConfigInvalid, "truncation could not be configured");
  }
  TokenizedSequence sequence;
  if (const auto error = adapter_->encode(text, true, sequence); error != TokenizerError::None) {
    tokenizerFailed(error, "window pass");
  }
  return sequence;
}
#else
// Declared so the header stays uniform; predict() never reaches these.
TokenizedSequence TextTokenEngine::encodeFull(const std::string&) {
  throw TextException(TextErrorCode::UnsupportedTask, "tokenizer component is not compiled in");
}

TokenizedSequence TextTokenEngine::encodeWindow(const std::string&) {
  throw TextException(TextErrorCode::UnsupportedTask, "tokenizer component is not compiled in");
}
#endif

std::vector<std::vector<WordPrediction>> TextTokenEngine::predict(const std::vector<std::string>& texts,
                                                                  NerAggregation aggregation) {
#ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer component is not compiled in; ner / pos need word boundaries from a tokenizer");
#else
  std::vector<TokenizedSequence> full;
  std::vector<TokenizedSequence> window;
  full.reserve(texts.size());
  window.reserve(texts.size());
  for (const std::string& text : texts) {
    full.push_back(encodeFull(text));
    window.push_back(encodeWindow(text));
  }

  // One rule, both entry points: -1 means "no word", real words are numbered
  // from 0 (dev/P1-extend.md §4.2). 0 cannot double as the sentinel because 0
  // is a legal first word - when it did, `The cat sat` lost its first word.
  // The adapter already reports -1 for specials, so nothing is shifted here.

  const TextBatch batch = buildTextBatchFromSequences(contract_, window, config_.padTokenId, config_.hasPadToken,
                                                     !contract_.typeIds.empty());

  // A word whose first or last subword fell outside the window is dropped as a
  // whole: half a word cannot carry a label (§4.3). The ids path has no
  // truncation to lose subwords to, so its rows never carry incomplete ids.
  std::vector<RowTokens> rows;
  rows.reserve(window.size());
  for (size_t row = 0; row < window.size(); ++row) {
    RowTokens view;
    view.length = static_cast<size_t>(batch.lengths[row]);
    view.wordIds = &window[row].wordIds;
    view.offsets = &window[row].offsets;
    view.specialMask = &window[row].specialMask;
    view.text = &texts[row];

    std::vector<std::int32_t> wordFirst;
    std::vector<std::int32_t> wordLast;
    const TokenizedSequence& fullSequence = full[row];
    for (size_t i = 0; i < fullSequence.wordIds.size(); ++i) {
      const std::int32_t wordId = fullSequence.wordIds[i];
      if (wordId < 0) continue;
      if (static_cast<size_t>(wordId) >= wordFirst.size()) {
        wordFirst.resize(static_cast<size_t>(wordId) + 1, -1);
        wordLast.resize(static_cast<size_t>(wordId) + 1, -1);
      }
      if (wordFirst[static_cast<size_t>(wordId)] < 0) wordFirst[static_cast<size_t>(wordId)] = static_cast<std::int32_t>(i);
      wordLast[static_cast<size_t>(wordId)] = static_cast<std::int32_t>(i);
    }
    for (size_t wordId = 0; wordId < wordFirst.size(); ++wordId) {
      const std::int32_t firstPos = wordFirst[wordId];
      const std::int32_t lastPos = wordLast[wordId];
      if (firstPos < 0 || lastPos < 0) continue;
      if (static_cast<size_t>(lastPos) >= view.length || static_cast<size_t>(firstPos) >= view.length) {
        view.incompleteIds.push_back(static_cast<std::int32_t>(wordId));
      }
    }
    rows.push_back(std::move(view));
  }

  return runRows(batch, rows, aggregation);
#endif
}

std::vector<std::vector<WordPrediction>> TextTokenEngine::predictFromIds(
    const std::vector<std::vector<std::int32_t>>& ids, const std::vector<std::vector<std::uint8_t>>* attentionMask,
    const std::vector<std::vector<std::int32_t>>& wordIds, const std::vector<std::vector<Utf16Span>>& offsets,
    const std::vector<std::string>& texts, NerAggregation aggregation) {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer is compiled in; use extractEntities(texts) instead");
#else
  if (ids.empty()) {
    throw TextException(TextErrorCode::InvalidInput, "ids must hold at least one row");
  }
  if (texts.size() != ids.size()) {
    throw TextException(TextErrorCode::InvalidInput, "texts and ids must have the same number of rows");
  }

  const TextBatch batch = buildBatchFromIds(contract_, ids, attentionMask, config_.padTokenId, config_.hasPadToken, !contract_.typeIds.empty());

  std::vector<RowTokens> rows;
  rows.reserve(ids.size());
  // Specials are identified by wordId -1 (the tokenizer convention): they are
  // skipped, exactly like a special token in the text path. A caller that pads
  // wordIds with 0 instead invents a word that spans the padding.
  std::vector<std::uint8_t> specialMask;
  for (size_t row = 0; row < ids.size(); ++row) {
    RowTokens view;
    view.length = static_cast<size_t>(batch.lengths[row]);
    view.wordIds = &wordIds[row];
    view.offsets = &offsets[row];
    view.text = &texts[row];
    view.specialMask = nullptr;
    rows.push_back(std::move(view));
  }
  (void)specialMask;

  return runRows(batch, rows, aggregation);
#endif
}

std::vector<std::vector<WordPrediction>> TextTokenEngine::runRows(const TextBatch& batch,
                                                                  const std::vector<RowTokens>& rows,
                                                                  NerAggregation aggregation) {
  SessionFeeder feeder(batch, contract_);

  const auto result = session_->run(inputNames(contract_), feeder.views(), {});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    runFailed(*error);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  const core::Tensor& logits = selectOutput(outputs, session_->outputs(), contract_.logits);
  const std::vector<std::int64_t>& shape = logits.shape();
  if (shape.size() != 3) {
    throw TextException(TextErrorCode::InferenceFailed, "token logits are not rank 3");
  }
  const size_t rowsCount = static_cast<size_t>(shape[0]);
  const size_t sequence = static_cast<size_t>(shape[1]);
  const size_t classes = static_cast<size_t>(shape[2]);
  if (logits.byteSize() !=
      checkedTensorBytes("token logits", checkedProduct("token logits", rowsCount, sequence,
                                                      TextErrorCode::InferenceFailed),
                         classes, sizeof(float), TextErrorCode::InferenceFailed)) {
    throw TextException(TextErrorCode::InferenceFailed, "token logits disagree with their shape");
  }
  if (rowsCount != batch.batchSize || sequence != batch.sequenceLength) {
    throw TextException(TextErrorCode::InferenceFailed, "token logits do not match the batch rectangle");
  }
  if (!contract_.id2label.empty() && contract_.id2label.size() != classes) {
    throw TextException(TextErrorCode::ModelContractMismatch, "the model changed its class count between runs");
  }

  const float* data = static_cast<const float*>(logits.data());
  requireFinite(data, rowsCount * sequence * classes, "token logits");
  std::vector<std::vector<WordPrediction>> out;
  out.reserve(batch.textCount);

  for (size_t row = 0; row < batch.textCount; ++row) {
    const RowTokens& tokens = rows[row];
    const size_t length = tokens.length;
    const std::string& input = *tokens.text;
    // One index per row: flushRun() slices the same input once per run.
    const Utf16ByteIndex units(input);

    std::vector<WordPrediction> words;
    WordRun run;
    std::vector<float> aggregate(classes, 0.0f);
    auto flushRun = [&]() {
      if (run.count == 0) return;
      finishSimpleAggregate(aggregate, aggregation, run.count);
      requireFinite(aggregate.data(), classes, "token aggregate");
      const std::vector<float> scores = activate(aggregate.data(), classes, contract_.activation);
      requireFinite(scores.data(), classes, "token scores");
      const std::optional<size_t> best = argmaxClass(scores.data(), classes);
      if (!best.has_value()) {
        throw TextException(TextErrorCode::InferenceFailed, "token logits contain no classes");
      }
      WordPrediction word;
      word.labelId = static_cast<std::int32_t>(*best);
      word.score = scores[*best];
      word.start = (*tokens.offsets)[run.first].start;
      word.end = (*tokens.offsets)[run.last].end;
      word.text = std::string(units.slice(word.start, word.end));
      words.push_back(std::move(word));
      run = WordRun();
    };

    for (size_t position = 0; position < length; ++position) {
      const std::int32_t wordId = (*tokens.wordIds)[position];
      const Utf16Span& span = (*tokens.offsets)[position];
      const bool special = tokens.specialMask != nullptr && (*tokens.specialMask)[position] != 0;
      const bool incomplete =
          std::find(tokens.incompleteIds.begin(), tokens.incompleteIds.end(), wordId) != tokens.incompleteIds.end();
      const bool valid = isWordPosition(wordId, special, span, incomplete);
      if (!valid) {
        flushRun();
        continue;
      }

      const float* tokenLogits = data + (row * sequence + position) * classes;
      if (run.count == 0 || run.wordId != wordId) {
        flushRun();
        run.wordId = wordId;
        run.first = position;
        run.last = position;
      }
      accumulateSubword(aggregate, std::span<const float>(tokenLogits, classes), aggregation, run.count);
      run.last = position;
      ++run.count;
    }
    flushRun();
    out.push_back(std::move(words));
  }
  return out;
}

std::vector<core::ExecutionEvidence> TextEncoderEngine::executionEvidence() const {
  if (!session_) return {};
  session_->finishProfiling();
  return session_->executionEvidence();
}

std::vector<core::ExecutionEvidence> TextClassifierEngine::executionEvidence() const {
  if (!session_) return {};
  session_->finishProfiling();
  return session_->executionEvidence();
}

std::vector<core::ExecutionEvidence> TextTokenEngine::executionEvidence() const {
  if (!session_) return {};
  session_->finishProfiling();
  return session_->executionEvidence();
}

}  // namespace nitro::onnx::text
