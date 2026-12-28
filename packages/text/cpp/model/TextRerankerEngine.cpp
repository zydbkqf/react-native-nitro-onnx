#include "model/TextRerankerEngine.hpp"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

#include "RerankScoring.hpp"
#include "SessionFeeder.hpp"
#include "TextErrors.hpp"
#include "model/CoreErrorMapping.hpp"
#include "model/CheckedSize.hpp"
#include "model/EnginePostProcess.hpp"

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/tensor.hpp"
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;

namespace {

[[noreturn]] void runFailed(const core::NativeError& error) {
  throwCoreRunError(error);
}

const core::Tensor& selectOutput(const std::vector<core::Tensor>& outputs,
                                 const std::vector<core::TensorInfo>& metadata,
                                 const std::string& name) {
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

}  // namespace

#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
namespace {

// §3.2: a pair rectangle built from already encoded pairs, because the pair
// entry is not the single-sequence `buildTextBatch` path (it carries type ids
// from the tokenizer under `typeIds: 'auto'`).
TextBatch buildPairBatch(const ModelContract& contract, const ModelConfig& config,
                         const std::vector<TokenizedPair>& pairs) {
  if (pairs.empty()) {
    throw TextException(TextErrorCode::InvalidInput, "pairs must hold at least one pair");
  }
  size_t widest = 0;
  for (const TokenizedPair& pair : pairs) {
    if (pair.ids.size() > contract.sequenceLength && contract.sequenceLength != 0) {
      throw TextException(TextErrorCode::InputTooLong,
                          "a pair encodes to " + std::to_string(pair.ids.size()) +
                              " tokens, the model caps at " + std::to_string(contract.sequenceLength));
    }
    widest = std::max(widest, pair.ids.size());
  }

  TextBatch batch;
  batch.textCount = pairs.size();
  batch.batchSize = contract.dynamicBatch ? pairs.size() : contract.fixedBatch;
  if (!contract.dynamicBatch && pairs.size() > contract.fixedBatch) {
    throw TextException(TextErrorCode::BatchTooLarge,
                        "the model has a fixed batch of " + std::to_string(contract.fixedBatch) + ", got " +
                            std::to_string(pairs.size()) + " pairs");
  }
  batch.sequenceLength = contract.fixedSequence() ? contract.sequenceLength : widest;

  const bool needsPadding =
      batch.batchSize > pairs.size() ||
      std::any_of(pairs.begin(), pairs.end(),
                  [&](const TokenizedPair& pair) { return pair.ids.size() < batch.sequenceLength; });
  if (needsPadding && !config.hasPadToken) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "padding.tokenId is required: pairs are padded to " +
                            std::to_string(batch.sequenceLength) + " over " +
                            std::to_string(batch.batchSize) + " rows");
  }

  const size_t cells = batch.batchSize * batch.sequenceLength;
  batch.ids.assign(cells, config.padTokenId);
  batch.mask.assign(cells, 0);
  if (!contract.typeIds.empty()) batch.typeIds.assign(cells, 0);
  batch.lengths.assign(batch.batchSize, 0);

  for (size_t b = 0; b < batch.batchSize; ++b) {
    const size_t base = b * batch.sequenceLength;
    if (b >= pairs.size()) continue;
    const TokenizedPair& pair = pairs[b];
    std::copy(pair.ids.begin(), pair.ids.end(), batch.ids.begin() + static_cast<std::ptrdiff_t>(base));
    std::fill(batch.mask.begin() + static_cast<std::ptrdiff_t>(base),
              batch.mask.begin() + static_cast<std::ptrdiff_t>(base + pair.ids.size()), 1);
    batch.lengths[b] = static_cast<std::int32_t>(pair.ids.size());
    // §3.1 `auto`: the tokenizer's type ids travel verbatim. `zeros` was already
    // rejected for pair tasks, and `none` leaves the tensor undeclared.
    if (contract.typeIdsMode == TypeIdsMode::Auto && !batch.typeIds.empty()) {
      std::copy(pair.typeIds.begin(), pair.typeIds.end(),
                batch.typeIds.begin() + static_cast<std::ptrdiff_t>(base));
    }
  }
  return batch;
}

}  // namespace
#endif

std::shared_ptr<TextRerankerEngine> TextRerankerEngine::create(
    std::shared_ptr<ns::NativeSession> session, AdapterPtr adapter, ModelContract contract,
    ModelConfig config, size_t truncationLimit) {
  if (contract.task != TaskKind::Rerank) {
    throw TextException(TextErrorCode::ConfigInvalid, "the engine needs task 'rerank'");
  }
  return std::shared_ptr<TextRerankerEngine>(
      new TextRerankerEngine(std::move(session), std::move(adapter), std::move(contract),
                             std::move(config), truncationLimit));
}

bool TextRerankerEngine::queryExceedsBudget(const std::string& query) const {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  if (truncationLimit_ == 0 || adapter_ == nullptr) return false;
  TokenizedSequence probe;
  if (adapter_->encode(query, false, probe) != TokenizerError::None) return false;
  // The template adds at least `[CLS] A [SEP] B [SEP]`; once the bare query
  // plus three specials cannot fit, `only_second` has nothing left to drop.
  return probe.ids.size() + 3 > truncationLimit_;
#else
  (void)query;
  return false;
#endif
}

void TextRerankerEngine::runChunk(const std::string& query, const std::vector<std::string>& documents,
                                  size_t begin, size_t end, std::vector<RankedDocumentScore>& out) {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  if (adapter_ == nullptr) {
    throw TextException(TextErrorCode::NotLoaded, "the reranker has no tokenizer");
  }
  std::vector<TokenizedPair> pairs;
  pairs.reserve(end - begin);
  for (size_t i = begin; i < end; ++i) {
    TokenizedPair pair;
    switch (adapter_->encodePair(query, documents[i], true, pair)) {
      case TokenizerError::None: break;
      case TokenizerError::InvalidUtf8Input:
        throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
      case TokenizerError::InputTooLong:
        throw TextException(TextErrorCode::InputTooLong,
                            "document " + std::to_string(i) + " exceeds the tokenizer range");
      case TokenizerError::AbiMismatch:
        // P1-E5 uses its own code; the adapter already failed at load for this,
        // so reaching it here is a build inconsistency.
        throw TextException(TextErrorCode::TokenizerAbiMismatch,
                            "the tokenizer ABI no longer matches the prebuilt library");
      default:
        if (queryExceedsBudget(query)) {
          // §3.2: only_second ran out of B-side tokens; falling back to cutting
          // the query is explicitly forbidden.
          throw TextException(TextErrorCode::InputTooLong,
                              "query plus template specials exceeds the budget at document " +
                                  std::to_string(i) + "; only_second cannot shrink the query");
        }
        throw TextException(TextErrorCode::ModelContractMismatch,
                            "tokenizer could not encode pair " + std::to_string(i) +
                                " (template and tokenizer.json disagree)");
    }
    pairs.push_back(std::move(pair));
  }

  const TextBatch batch = buildPairBatch(contract_, config_, pairs);
  SessionFeeder feeder(batch, contract_);
  const auto result = session_->run(inputNames(contract_), feeder.views(), {});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) {
    runFailed(*error);
  }
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  const core::Tensor& logits = selectOutput(outputs, session_->outputs(), contract_.logits);
  const std::vector<std::int64_t>& shape = logits.shape();
  if (shape.size() != 2) {
    throw TextException(TextErrorCode::InferenceFailed, "rerank logits are not rank 2");
  }
  // A negative extent must not wrap through the size_t cast below; reject it first.
  if (shape[0] < 0 || shape[1] < 0) {
    throw TextException(TextErrorCode::InferenceFailed, "rerank logits carry a negative shape extent");
  }
  const size_t rows = static_cast<size_t>(shape[0]);
  const size_t classes = static_cast<size_t>(shape[1]);
  if (logits.byteSize() !=
      checkedTensorBytes("rerank logits", rows, classes, sizeof(float), TextErrorCode::InferenceFailed)) {
    throw TextException(TextErrorCode::InferenceFailed, "logits disagree with their shape");
  }
  if (rows < batch.textCount) {
    throw TextException(TextErrorCode::InferenceFailed, "logits rows do not cover the real pairs");
  }

  const float* data = static_cast<const float*>(logits.data());
  out.reserve(out.size() + (end - begin));
  for (size_t row = 0; row < end - begin; ++row) {
    requireFinite(data + row * classes, classes, "rerank logits");
    const double score = combineScore(data + row * classes, classes, contract_.scoreMode);
    if (std::isnan(score)) {
      throw TextException(TextErrorCode::ModelContractMismatch,
                          "scoreMode does not match C = " + std::to_string(classes) +
                              " (logit/sigmoid need C == 1, softmax1 needs C == 2)");
    }
    RankedDocumentScore entry;
    entry.index = static_cast<std::int32_t>(begin + row);
    entry.score = score;
    out.push_back(entry);
  }
#else
  (void)query;
  (void)documents;
  (void)begin;
  (void)end;
  (void)out;
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer component is not compiled in; task 'rerank' is unavailable");
#endif
}

std::vector<RankedDocumentScore> TextRerankerEngine::rerank(const std::string& query,
                                                           const std::vector<std::string>& documents,
                                                           size_t topK) {
  if (documents.empty() || topK == 0) return {};

  // §3.12: chunking is the reranker's own business; BATCH_TOO_LARGE never
  // reaches this interface. A fixed-batch model still bounds the chunk size.
  size_t chunk = contract_.maxBatchSize;
  if (!contract_.dynamicBatch && contract_.fixedBatch > 0) {
    chunk = std::min(chunk, contract_.fixedBatch);
  }
  if (chunk == 0) chunk = 1;

  std::vector<RankedDocumentScore> all;
  all.reserve(documents.size());
  for (size_t begin = 0; begin < documents.size(); begin += chunk) {
    runChunk(query, documents, begin, std::min(begin + chunk, documents.size()), all);
  }

  sortAndTruncate(all, topK);
  return all;
}

TextRerankerEngine::TextRerankerEngine(std::shared_ptr<ns::NativeSession> session, AdapterPtr adapter,
                                       ModelContract contract, ModelConfig config,
                                       size_t truncationLimit)
    : session_(std::move(session)),
      adapter_(std::move(adapter)),
      contract_(std::move(contract)),
      config_(std::move(config)),
      truncationLimit_(truncationLimit) {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  if (adapter_ != nullptr) validatePaddingTokenId(config_, adapter_->vocabSize());
#endif
}

std::vector<core::ExecutionEvidence> TextRerankerEngine::executionEvidence() const {
  if (!session_) return {};
  session_->finishProfiling();
  return session_->executionEvidence();
}

}  // namespace nitro::onnx::text
