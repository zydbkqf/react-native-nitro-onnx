#include "model/NliEngine.hpp"

#include <algorithm>
#include <limits>
#include <utility>
#include <vector>

#include "SessionFeeder.hpp"
#include "TextErrors.hpp"
#include "model/CoreErrorMapping.hpp"
#include "model/CheckedSize.hpp"
#include "model/NliScoring.hpp"

#include "base/utf8_offset.hpp"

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

std::shared_ptr<NliEngine> NliEngine::create(std::shared_ptr<ns::NativeSession> session,
                                             AdapterPtr adapter, ModelContract contract,
                                             ModelConfig config,
                                             model::PairTruncationPolicy policy) {
  if (contract.task != TaskKind::Nli) {
    throw TextException(TextErrorCode::ConfigInvalid, "the engine needs task 'nli'");
  }
  // Every reference needs two rows (forward and backward). A graph fixed at one
  // row can never run a pair, and discovering that at the first judge() call
  // would look like a model problem rather than a configuration one.
  if (!contract.dynamicBatch && contract.fixedBatch < 2) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "task 'nli' needs a batch of at least 2: each reference runs twice");
  }
  return std::shared_ptr<NliEngine>(new NliEngine(std::move(session), std::move(adapter),
                                                  std::move(contract), std::move(config), policy));
}

NliEngine::NliEngine(std::shared_ptr<ns::NativeSession> session, AdapterPtr adapter,
                     ModelContract contract, ModelConfig config, model::PairTruncationPolicy policy)
    : session_(std::move(session)),
      adapter_(std::move(adapter)),
      contract_(std::move(contract)),
      config_(std::move(config)),
      policy_(policy) {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  // A window of 0 means the graph is fully dynamic: nothing to budget against,
  // and the session's own limits decide. Any other value is content budget =
  // window - template, measured rather than assumed, because the template size
  // differs between checkpoints (single [SEP] vs [CLS]/[SEP]/[SEP]).
  if (contract_.sequenceLength == 0) {
    contentBudget_ = std::numeric_limits<std::size_t>::max() / 4;
  } else {
    std::size_t specials = 0;
    if (adapter_ != nullptr) {
      TokenizedPair probe;
      TokenizedSequence left;
      TokenizedSequence right;
      if (adapter_->encodePair("x", "y", true, probe) == TokenizerError::None &&
          adapter_->encode("x", false, left) == TokenizerError::None &&
          adapter_->encode("y", false, right) == TokenizerError::None) {
        const std::size_t content = left.ids.size() + right.ids.size();
        specials = probe.ids.size() > content ? probe.ids.size() - content : 0;
      }
    }
    contentBudget_ = contract_.sequenceLength > specials ? contract_.sequenceLength - specials : 0;
  }
#else
  (void)adapter;
#endif
}

NliEngine::EncodedSide NliEngine::encodeSide(std::string_view text) const {
  EncodedSide side;
  side.text.assign(text);
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  if (adapter_ == nullptr) {
    throw TextException(TextErrorCode::NotLoaded, "the matcher has no tokenizer");
  }
  if (adapter_->encode(text, false, side.sequence) != TokenizerError::None) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }
#endif
  return side;
}

// Cuts on a token boundary without decoding: the last kept token's offset ends
// at a UTF-16 index, and `Utf16ByteIndex` turns that into a byte position.
// Decoding a token prefix does not round-trip - byte-level BPE can end a prefix
// mid-character - and re-encoding that prefix need not give the same count.
std::string NliEngine::sliceToTokens(const EncodedSide& side, std::size_t tokens) const {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  if (side.sequence.ids.size() <= tokens) return side.text;
  if (tokens == 0 || side.sequence.offsets.size() < tokens) {
    // Both budgets are at least one token, so this can only be a template whose
    // offsets do not cover its ids: a tokenizer contract violation, not input.
    throw TextException(TextErrorCode::ModelContractMismatch,
                        "tokenizer offsets do not cover the tokens being kept");
  }
  const int32_t end = side.sequence.offsets[tokens - 1].end;
  if (end <= 0) throw TextException(TextErrorCode::ModelContractMismatch, "kept tokens carry no span");
  return std::string(Utf16ByteIndex(side.text).slice(0, end));
#else
  (void)tokens;
  return side.text;
#endif
}

void NliEngine::runChunk(const std::string& answer, const std::vector<std::string>& references,
                         std::size_t begin, std::size_t end,
                         std::vector<model::PairJudgement>& out) {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  if (adapter_ == nullptr) {
    throw TextException(TextErrorCode::NotLoaded, "the matcher has no tokenizer");
  }

  struct PreparedPair {
    std::string first;
    std::string second;
    bool answerTruncated = false;
    bool referenceTruncated = false;
  };

  std::vector<PreparedPair> prepared;
  prepared.reserve((end - begin) * 2);
  // The answer is the same text for every reference in the chunk, so it is
  // encoded once per chunk rather than once per reference.
  const EncodedSide answerSide = encodeSide(answer);
  const std::size_t answerTokens = answerSide.sequence.ids.size();

  for (std::size_t i = begin; i < end; ++i) {
    const std::string& reference = references[i];
    // Encoded once each: the count and the cut point come from the same
    // sequence, so the budget can never be computed against a different
    // tokenization than the one that gets sliced.
    const EncodedSide referenceSide = encodeSide(reference);
    const std::size_t referenceTokens = referenceSide.sequence.ids.size();

    // §8.6: one budget per (reference, answer), used by both directions. If the
    // two directions computed their own, min(f, b) would compare two inputs of
    // different shapes without any field in the result being able to say so.
    const auto budget = model::allocatePair(policy_, referenceTokens, answerTokens, contentBudget_);
    if (!budget.has_value()) {
      throw TextException(TextErrorCode::InputTooLong,
                          "reference " + std::to_string(i) + " (" + std::to_string(referenceTokens) +
                              " tokens) plus the pair template leaves no room under policy '" +
                              model::toString(policy_) + "'");
    }

    const std::string cutReference = sliceToTokens(referenceSide, budget->reference);
    const std::string cutAnswer = sliceToTokens(answerSide, budget->answer);

    const bool referenceFirst = model::placePair(contract_.premiseSide, model::PairDirection::Forward)
                                    .referenceInFirst;
    prepared.push_back(PreparedPair{referenceFirst ? cutReference : cutAnswer,
                                    referenceFirst ? cutAnswer : cutReference,
                                    budget->answerTruncated, budget->referenceTruncated});
    // Backward swaps the two texts: the reference moves to the other slot.
    prepared.push_back(PreparedPair{referenceFirst ? cutAnswer : cutReference,
                                    referenceFirst ? cutReference : cutAnswer,
                                    budget->answerTruncated, budget->referenceTruncated});
  }

  std::vector<TokenizedPair> encoded;
  encoded.reserve(prepared.size());
  for (std::size_t row = 0; row < prepared.size(); ++row) {
    TokenizedPair pair;
    const TokenizerError status = adapter_->encodePair(prepared[row].first, prepared[row].second,
                                                       true, pair);
    if (status != TokenizerError::None) {
      // The budget already guaranteed room, so a failure here means the
      // template and tokenizer.json disagree rather than that the input is long.
      const char* code = status == TokenizerError::InvalidUtf8Input ? "input is not well-formed UTF-8"
                                                                   : "the tokenizer could not encode the pair";
      throw TextException(status == TokenizerError::InvalidUtf8Input ? TextErrorCode::InvalidUnicodeInput
                                                                     : TextErrorCode::ModelContractMismatch,
                          code);
    }
    encoded.push_back(std::move(pair));
  }

  TextBatch batch;
  batch.textCount = encoded.size();
  batch.batchSize = contract_.dynamicBatch ? encoded.size() : contract_.fixedBatch;
  std::size_t widest = 0;
  for (const TokenizedPair& pair : encoded) widest = std::max(widest, pair.ids.size());
  batch.sequenceLength = contract_.fixedSequence() ? contract_.sequenceLength : widest;

  const bool needsPadding =
      batch.batchSize > encoded.size() ||
      std::any_of(encoded.begin(), encoded.end(),
                  [&](const TokenizedPair& pair) { return pair.ids.size() < batch.sequenceLength; });
  if (needsPadding && !config_.hasPadToken) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "padding.tokenId is required: pairs are padded to " +
                            std::to_string(batch.sequenceLength) + " over " +
                            std::to_string(batch.batchSize) + " rows");
  }

  const std::size_t cells = batch.batchSize * batch.sequenceLength;
  batch.ids.assign(cells, config_.padTokenId);
  batch.mask.assign(cells, 0);
  if (!contract_.typeIds.empty()) batch.typeIds.assign(cells, 0);
  batch.lengths.assign(batch.batchSize, 0);

  for (std::size_t b = 0; b < batch.batchSize; ++b) {
    const std::size_t base = b * batch.sequenceLength;
    if (b >= encoded.size()) continue;
    const TokenizedPair& pair = encoded[b];
    std::copy(pair.ids.begin(), pair.ids.end(), batch.ids.begin() + static_cast<std::ptrdiff_t>(base));
    std::fill(batch.mask.begin() + static_cast<std::ptrdiff_t>(base),
              batch.mask.begin() + static_cast<std::ptrdiff_t>(base + pair.ids.size()), 1);
    batch.lengths[b] = static_cast<std::int32_t>(pair.ids.size());
    if (contract_.typeIdsMode == TypeIdsMode::Auto && !batch.typeIds.empty()) {
      std::copy(pair.typeIds.begin(), pair.typeIds.end(),
                batch.typeIds.begin() + static_cast<std::ptrdiff_t>(base));
    }
  }

  SessionFeeder feeder(batch, contract_);
  const auto result = session_->run(inputNames(contract_), feeder.views(), {});
  if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) runFailed(*error);
  const std::vector<core::Tensor>& outputs = std::get<std::vector<core::Tensor>>(result);
  const core::Tensor& logits = selectOutput(outputs, session_->outputs(), contract_.logits);
  const std::vector<std::int64_t>& shape = logits.shape();
  if (shape.size() != 2 || shape[1] != 3) {
    throw TextException(TextErrorCode::InferenceFailed, "nli logits are not [rows, 3]");
  }
  const std::size_t rows = static_cast<std::size_t>(shape[0]);
  if (logits.byteSize() !=
      checkedTensorBytes("nli logits", rows, 3, sizeof(float), TextErrorCode::InferenceFailed)) {
    throw TextException(TextErrorCode::InferenceFailed, "logits disagree with their shape");
  }
  if (rows < encoded.size()) {
    throw TextException(TextErrorCode::InferenceFailed, "logits rows do not cover the pairs");
  }

  const float* data = static_cast<const float*>(logits.data());
  out.reserve(out.size() + (end - begin));
  for (std::size_t i = begin; i < end; ++i) {
    const std::size_t row = (i - begin) * 2;
    std::string error;
    const auto forward = model::summarizeNliRow(data + row * 3, 3, contract_.nliEntailment,
                                                contract_.nliNeutral, contract_.nliContradiction, &error);
    if (!forward.has_value()) throw TextException(TextErrorCode::InferenceFailed, error);
    const auto backward = model::summarizeNliRow(data + (row + 1) * 3, 3, contract_.nliEntailment,
                                                 contract_.nliNeutral, contract_.nliContradiction, &error);
    if (!backward.has_value()) throw TextException(TextErrorCode::InferenceFailed, error);

    model::PairJudgement judgement;
    judgement.forwardEntailment = forward->entailment;
    judgement.forwardContradiction = forward->contradiction;
    judgement.backwardEntailment = backward->entailment;
    judgement.backwardContradiction = backward->contradiction;
    judgement.answerTruncated = prepared[row].answerTruncated;
    judgement.referenceTruncated = prepared[row].referenceTruncated;
    out.push_back(judgement);
  }
#else
  (void)answer;
  (void)references;
  (void)begin;
  (void)end;
  (void)out;
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer component is not compiled in; task 'nli' is unavailable");
#endif
}

std::vector<model::PairJudgement> NliEngine::judge(const std::string& answer,
                                                   const std::vector<std::string>& references) {
  if (references.empty()) return {};

  // §8.5: a blank reference is a configuration error, not a judgement. An empty
  // side encodes to the template alone, which is exactly the input the design
  // forbids; the index is in the message because with several references the
  // caller cannot otherwise tell which one is at fault.
  for (std::size_t i = 0; i < references.size(); ++i) {
    if (isBlankText(references[i])) {
      throw TextException(TextErrorCode::ConfigInvalid,
                          "reference " + std::to_string(i) + " is empty or whitespace");
    }
  }

  // Two rows per reference; a fixed-batch graph still bounds the chunk.
  std::size_t chunk = contract_.maxBatchSize == 0 ? 1 : contract_.maxBatchSize / 2;
  if (!contract_.dynamicBatch && contract_.fixedBatch > 0) chunk = std::min(chunk, contract_.fixedBatch / 2);
  if (chunk == 0) chunk = 1;

  std::vector<model::PairJudgement> all;
  all.reserve(references.size());
  for (std::size_t begin = 0; begin < references.size(); begin += chunk) {
    runChunk(answer, references, begin, std::min(begin + chunk, references.size()), all);
  }
  return all;
}

std::vector<core::ExecutionEvidence> NliEngine::executionEvidence() const {
  if (!session_) return {};
  session_->finishProfiling();
  return session_->executionEvidence();
}

}  // namespace nitro::onnx::text