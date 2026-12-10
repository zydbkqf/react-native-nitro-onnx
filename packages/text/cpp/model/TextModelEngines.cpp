#include "TextModelEngines.hpp"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <utility>

#include "PoolingEngine.hpp"
#include "base/utf8_offset.hpp"
#include "TextBatchBuilder.hpp"
#include "tokenizer/tokenizer_adapter.hpp"
#include "TextErrors.hpp"

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;

namespace {

// Packs one batch into the exact dtypes the graph declared. The vectors stay
// owned here, so the views borrowed by run() remain valid for the call.
class SessionFeeder {
 public:
  SessionFeeder(const TextBatch& batch, const ModelContract& contract) : batch_(batch) {
    const size_t cells = batch.batchSize * batch.sequenceLength;
    names_.push_back(contract.inputIds);
    ids_ = makeStorage(batch.ids, contract.inputIdsDtype);

    if (!contract.attentionMask.empty()) {
      names_.push_back(contract.attentionMask);
      mask_ = makeStorage(batch.mask, contract.attentionMaskDtype);
    }
    if (!contract.typeIds.empty()) {
      names_.push_back(contract.typeIds);
      typeIds_ = makeStorage(batch.typeIds, contract.typeIdsDtype);
    }
    shape_ = {static_cast<std::int64_t>(batch.batchSize), static_cast<std::int64_t>(batch.sequenceLength)};
    (void)cells;

    views_.reserve(names_.size());
    addView(ids_, contract.inputIdsDtype);
    if (!contract.attentionMask.empty()) addView(mask_, contract.attentionMaskDtype);
    if (!contract.typeIds.empty()) addView(typeIds_, contract.typeIdsDtype);
  }

  const std::vector<std::string>& names() const { return names_; }
  const std::vector<core::TensorView>& views() const { return views_; }

 private:
  // int32 and int64 are the only dtypes resolveContract() lets through.
  struct Storage {
    std::vector<std::int32_t> ids32;
    std::vector<std::int64_t> ids64;
    const void* data() const {
      return ids64.empty() ? static_cast<const void*>(ids32.data()) : static_cast<const void*>(ids64.data());
    }
  };

  static Storage makeStorage(const std::vector<std::uint8_t>& source, core::DType dtype) {
    Storage storage;
    storage.ids32.reserve(source.size());
    for (std::uint8_t value : source) storage.ids32.push_back(value);
    if (dtype == core::DType::Int64) {
      storage.ids64.assign(storage.ids32.begin(), storage.ids32.end());
      storage.ids32.clear();
    }
    return storage;
  }

  static Storage makeStorage(const std::vector<std::int32_t>& source, core::DType dtype) {
    Storage storage;
    if (dtype == core::DType::Int64) {
      storage.ids64.assign(source.begin(), source.end());
    } else {
      storage.ids32 = source;
    }
    return storage;
  }

  void addView(const Storage& storage, core::DType dtype) {
    const size_t elements = batch_.batchSize * batch_.sequenceLength;
    const size_t elementBytes = dtype == core::DType::Int64 ? sizeof(std::int64_t) : sizeof(std::int32_t);
    views_.push_back(core::TensorView{storage.data(), elements * elementBytes, shape_, dtype});
  }

  const TextBatch& batch_;
  std::vector<std::string> names_;
  Storage ids_;
  Storage mask_;
  Storage typeIds_;
  std::vector<std::int64_t> shape_;
  std::vector<core::TensorView> views_;
};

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

// A run failure is INFERENCE_FAILED; the detail is whatever the runtime said,
// which is the only place that names the failing node.
[[noreturn]] void runFailed(const core::NativeError& error) {
  throw TextException(TextErrorCode::InferenceFailed, error.message);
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
      config_(std::move(config)) {}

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
  return runRectangle(buildBatchFromIds(contract_, ids, attentionMask, !contract_.typeIds.empty()));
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
    if (hidden.byteSize() != rows * sequence * dim * sizeof(float)) {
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
    if (pooled.byteSize() != rows * dim * sizeof(float)) {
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
  if (!contract_.dynamicBatch && contract_.fixedBatch != 2) {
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
      config_(std::move(config)) {}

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
  return applyBatch(buildBatchFromIds(contract_, ids, attentionMask, !contract_.typeIds.empty()), topK, all);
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
  if (logits.byteSize() != rows * classes * sizeof(float)) {
    throw TextException(TextErrorCode::InferenceFailed, "logits disagree with their shape");
  }
  if (!contract_.id2label.empty() && contract_.id2label.size() != classes) {
    throw TextException(TextErrorCode::ModelContractMismatch, "the model changed its class count between runs");
  }

  const float* data = static_cast<const float*>(logits.data());
  ClassifyOutcome out;
  out.isProbability = contract_.activation != Activation::None;
  out.rows.reserve(batch.textCount);

  const size_t keep = all ? classes : std::min(topK, classes);
  for (size_t row = 0; row < batch.textCount; ++row) {
    const std::vector<float> scores = activate(data + row * classes, classes, contract_.activation);
    std::vector<LabelScore> rowScores(classes);
    for (size_t c = 0; c < classes; ++c) {
      rowScores[c].id = static_cast<std::int32_t>(c);
      rowScores[c].score = scores[c];
    }
    // Ties keep the lower id first so the order is reproducible.
    std::stable_sort(rowScores.begin(), rowScores.end(),
                     [](const LabelScore& left, const LabelScore& right) { return left.score > right.score; });
    rowScores.resize(keep);
    out.rows.push_back(std::move(rowScores));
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

  const TextBatch batch = buildBatchFromIds(contract_, ids, attentionMask, !contract_.typeIds.empty());

  std::vector<RowTokens> rows;
  rows.reserve(ids.size());
  // Specials are identified by wordId 0 (the tokenizer convention): they are
  // skipped, exactly like a special token in the text path.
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
  if (logits.byteSize() != rowsCount * sequence * classes * sizeof(float)) {
    throw TextException(TextErrorCode::InferenceFailed, "token logits disagree with their shape");
  }
  if (rowsCount != batch.batchSize || sequence != batch.sequenceLength) {
    throw TextException(TextErrorCode::InferenceFailed, "token logits do not match the batch rectangle");
  }
  if (!contract_.id2label.empty() && contract_.id2label.size() != classes) {
    throw TextException(TextErrorCode::ModelContractMismatch, "the model changed its class count between runs");
  }

  const float* data = static_cast<const float*>(logits.data());
  std::vector<std::vector<WordPrediction>> out;
  out.reserve(batch.textCount);

  for (size_t row = 0; row < batch.textCount; ++row) {
    const RowTokens& tokens = rows[row];
    const size_t length = tokens.length;
    const std::string& input = *tokens.text;

    std::vector<WordPrediction> words;
    WordRun run;
    std::vector<float> aggregate(classes, 0.0f);
    auto flushRun = [&]() {
      if (run.count == 0) return;
      if (aggregation == NerAggregation::Simple && run.count > 1) {
        for (size_t c = 0; c < classes; ++c) aggregate[c] /= static_cast<float>(run.count);
      }
      const std::vector<float> scores = activate(aggregate.data(), classes, contract_.activation);
      size_t best = 0;
      for (size_t c = 1; c < classes; ++c) {
        if (scores[c] > scores[best]) best = c;
      }
      WordPrediction word;
      word.labelId = static_cast<std::int32_t>(best);
      word.score = scores[best];
      word.start = (*tokens.offsets)[run.first].start;
      word.end = (*tokens.offsets)[run.last].end;
      word.text = utf8SliceUtf16(input, word.start, word.end);
      words.push_back(std::move(word));
      run = WordRun();
    };

    for (size_t position = 0; position < length; ++position) {
      const std::int32_t wordId = (*tokens.wordIds)[position];
      const Utf16Span& span = (*tokens.offsets)[position];
      const bool special = tokens.specialMask != nullptr && (*tokens.specialMask)[position] != 0;
      const bool valid = wordId > 0 && !special && span.start >= 0 && span.end > span.start &&
                         std::find(tokens.incompleteIds.begin(), tokens.incompleteIds.end(), wordId) ==
                             tokens.incompleteIds.end();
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
        std::copy(tokenLogits, tokenLogits + classes, aggregate.begin());
      } else if (aggregation == NerAggregation::Max) {
        for (size_t c = 0; c < classes; ++c) aggregate[c] = std::max(aggregate[c], tokenLogits[c]);
      } else if (aggregation == NerAggregation::Simple) {
        for (size_t c = 0; c < classes; ++c) aggregate[c] += tokenLogits[c];
      }
      run.last = position;
      ++run.count;
    }
    flushRun();
    out.push_back(std::move(words));
  }
  return out;
}

}  // namespace nitro::onnx::text
