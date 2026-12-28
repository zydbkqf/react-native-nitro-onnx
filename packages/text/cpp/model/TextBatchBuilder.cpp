#include "TextBatchBuilder.hpp"

#include <algorithm>
#include <limits>
#include <string>

#include "TextErrors.hpp"
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
#include "tokenizer/tokenizer_adapter.hpp"
#endif

namespace nitro::onnx::text {

namespace {

[[noreturn]] void tooLarge(const std::string& detail) {
  throw TextException(TextErrorCode::BatchTooLarge, detail);
}

}  // namespace

namespace {

// Shared tail: sizes checked, rows padded into the contract's rectangle.
TextBatch packBatch(const ModelContract& contract, const std::vector<std::vector<int32_t>>& rows, size_t textCount,
                    int32_t padTokenId, bool hasPadToken, bool emitTypeIds) {
  if (textCount > contract.maxBatchSize) {
    tooLarge("texts holds " + std::to_string(textCount) + " items, maxBatchSize is " +
             std::to_string(contract.maxBatchSize));
  }
  if (!contract.dynamicBatch && textCount > contract.fixedBatch) {
    tooLarge("the model has a fixed batch of " + std::to_string(contract.fixedBatch) + ", got " +
             std::to_string(textCount) + " items");
  }

  TextBatch batch;
  batch.textCount = textCount;
  batch.batchSize = contract.dynamicBatch ? textCount : contract.fixedBatch;

  size_t widest = 0;
  for (const std::vector<int32_t>& row : rows) {
    if (row.size() > contract.sequenceLength) {
      throw TextException(TextErrorCode::InputTooLong,
                          "a text encodes to " + std::to_string(row.size()) + " tokens, the model caps at " +
                              std::to_string(contract.sequenceLength));
    }
    widest = std::max(widest, row.size());
  }

  batch.sequenceLength = contract.fixedSequence() ? contract.sequenceLength : widest;
  const bool needsPadding = batch.sequenceLength > 0 &&
                            (batch.batchSize > rows.size() ||
                             std::any_of(rows.begin(), rows.end(),
                                         [&](const std::vector<int32_t>& row) { return row.size() < batch.sequenceLength; }));
  if (needsPadding && !hasPadToken) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "padding.tokenId is required: the batch is padded to " + std::to_string(batch.sequenceLength) +
                            " over " + std::to_string(batch.batchSize) + " rows");
  }

  const size_t cells = batch.batchSize * batch.sequenceLength;
  batch.ids.assign(cells, padTokenId);
  batch.mask.assign(cells, 0);
  if (emitTypeIds) batch.typeIds.assign(cells, 0);
  batch.lengths.assign(batch.batchSize, 0);

  for (size_t b = 0; b < batch.batchSize; ++b) {
    const size_t base = b * batch.sequenceLength;
    if (b < rows.size()) {
      const std::vector<int32_t>& row = rows[b];
      std::copy(row.begin(), row.end(), batch.ids.begin() + static_cast<std::ptrdiff_t>(base));
      std::fill(batch.mask.begin() + static_cast<std::ptrdiff_t>(base),
                batch.mask.begin() + static_cast<std::ptrdiff_t>(base + row.size()), 1);
      batch.lengths[b] = static_cast<int32_t>(row.size());
    }
  }
  return batch;
}

}  // namespace

TextBatch buildTextBatchFromSequences(const ModelContract& contract, const std::vector<TokenizedSequence>& sequences,
                                      int32_t padTokenId, bool hasPadToken, bool emitTypeIds) {
#ifdef NITRO_ONNX_TEXT_HAS_TOKENIZERS
  if (sequences.empty()) {
    throw TextException(TextErrorCode::InvalidInput, "texts must hold at least one string");
  }
  std::vector<std::vector<int32_t>> rows;
  rows.reserve(sequences.size());
  for (const TokenizedSequence& sequence : sequences) rows.push_back(sequence.ids);
  return packBatch(contract, rows, sequences.size(), padTokenId, hasPadToken, emitTypeIds);
#else
  (void)contract;
  (void)sequences;
  (void)padTokenId;
  (void)hasPadToken;
  (void)emitTypeIds;
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer component is not compiled in; pass ids to the model tasks instead");
#endif
}

TextBatch buildBatchFromIds(const ModelContract& contract, const std::vector<std::vector<std::int32_t>>& ids,
                            const std::vector<std::vector<std::uint8_t>>* attentionMask,
                            int32_t padTokenId, bool hasPadToken, bool emitTypeIds) {
  if (ids.empty()) {
    throw TextException(TextErrorCode::InvalidInput, "ids must hold at least one row");
  }
  if (ids.size() > contract.maxBatchSize) {
    tooLarge("ids holds " + std::to_string(ids.size()) + " rows, maxBatchSize is " +
             std::to_string(contract.maxBatchSize));
  }
  if (!contract.dynamicBatch && ids.size() > contract.fixedBatch) {
    tooLarge("the model has a fixed batch of " + std::to_string(contract.fixedBatch) + ", got " + std::to_string(ids.size()) +
             " rows");
  }
  const size_t width = ids.front().size();
  if (width == 0) {
    throw TextException(TextErrorCode::InvalidInput, "ids rows must not be empty");
  }
  for (const auto& row : ids) {
    if (row.size() != width) {
      throw TextException(TextErrorCode::InvalidInput, "ids rows must all have the same length; the caller pads");
    }
  }
  if (attentionMask != nullptr) {
    if (attentionMask->size() != ids.size()) {
      throw TextException(TextErrorCode::InvalidInput, "attentionMask must have one row per ids row");
    }
    for (const auto& row : *attentionMask) {
      if (row.size() != width) {
        throw TextException(TextErrorCode::InvalidInput, "attentionMask rows must match the ids width");
      }
    }
  }

  // The ids path has no truncation of its own, so the model's own sequence rule
  // is the only bound. A fixed-extent model demands the exact width; a dynamic
  // one still cannot exceed the declared maximum (design §6.4).
  if (width > static_cast<size_t>(std::numeric_limits<std::int32_t>::max())) {
    throw TextException(TextErrorCode::InvalidInput, "ids rows are too wide");
  }
  if (contract.sequenceLength != 0) {
    if (contract.fixedSequence()) {
      if (width != contract.sequenceLength) {
        throw TextException(TextErrorCode::ModelContractMismatch,
                            "the model has a fixed sequence length of " + std::to_string(contract.sequenceLength) +
                                ", the caller must pad ids to it");
      }
    } else if (width > contract.sequenceLength) {
      throw TextException(TextErrorCode::InputTooLong,
                          "ids are " + std::to_string(width) + " wide, maxSequenceLength is " +
                              std::to_string(contract.sequenceLength));
    }
  }

  TextBatch batch;
  batch.textCount = ids.size();
  batch.batchSize = contract.dynamicBatch ? ids.size() : contract.fixedBatch;
  batch.sequenceLength = width;
  // Rows beyond the supplied text are pad rows; fill the configured pad token
  // rather than 0 when one is declared.
  const int32_t padId = hasPadToken ? padTokenId : 0;
  batch.ids.assign(batch.batchSize * width, padId);
  batch.mask.assign(batch.batchSize * width, 0);
  batch.lengths.assign(batch.batchSize, 0);
  if (emitTypeIds && !contract.typeIds.empty()) batch.typeIds.assign(batch.batchSize * width, 0);

  for (size_t row = 0; row < ids.size(); ++row) {
    std::copy(ids[row].begin(), ids[row].end(), batch.ids.begin() + static_cast<std::ptrdiff_t>(row * width));
    for (size_t i = 0; i < width; ++i) {
      batch.mask[row * width + i] =
          attentionMask == nullptr ? 1 : (*attentionMask)[row][i];
    }
    batch.lengths[row] = static_cast<std::int32_t>(width);
  }
  return batch;
}

#ifndef NITRO_ONNX_TEXT_HAS_TOKENIZERS
TextBatch buildTextBatch(const TokenizerAdapter&, const ModelContract&, const std::vector<std::string>&,
                         const std::string&, int32_t, bool, bool) {
  throw TextException(TextErrorCode::UnsupportedTask,
                      "tokenizer component is not compiled in; pass ids via the *Ids() entry points");
}
#else
TextBatch buildTextBatch(const TokenizerAdapter& adapter, const ModelContract& contract,
                         const std::vector<std::string>& texts, const std::string& prefix,
                         int32_t padTokenId, bool hasPadToken, bool emitTypeIds) {
  if (texts.empty()) {
    throw TextException(TextErrorCode::InvalidInput, "texts must hold at least one string");
  }
  if (texts.size() > contract.maxBatchSize) {
    tooLarge("texts holds " + std::to_string(texts.size()) + " items, maxBatchSize is " +
             std::to_string(contract.maxBatchSize));
  }
  if (!contract.dynamicBatch && texts.size() > contract.fixedBatch) {
    tooLarge("the model has a fixed batch of " + std::to_string(contract.fixedBatch) + ", got " +
             std::to_string(texts.size()) + " items");
  }

  TextBatch batch;
  batch.textCount = texts.size();
  batch.batchSize = contract.dynamicBatch ? texts.size() : contract.fixedBatch;

  // Encode every row first: the widest row decides the rectangle for a dynamic
  // sequence, and a fixed sequence dictates it outright.
  std::vector<std::vector<int32_t>> rows;
  rows.reserve(texts.size());
  size_t widest = 0;
  for (const std::string& text : texts) {
    TokenizedSequence sequence;
    const std::string full = prefix.empty() ? text : prefix + text;
    switch (adapter.encode(full, true, sequence)) {
      case TokenizerError::None: break;
      case TokenizerError::InvalidUtf8Input:
        throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
      default:
        throw TextException(TextErrorCode::InferenceFailed, "tokenizer could not encode the text");
    }
    if (sequence.ids.size() > contract.sequenceLength) {
      throw TextException(TextErrorCode::InputTooLong,
                          "a text encodes to " + std::to_string(sequence.ids.size()) + " tokens, the model caps at " +
                              std::to_string(contract.sequenceLength));
    }
    widest = std::max(widest, sequence.ids.size());
    rows.push_back(std::move(sequence.ids));
  }

  batch.sequenceLength = contract.fixedSequence() ? contract.sequenceLength : widest;
  const bool needsPadding = batch.sequenceLength > 0 &&
                            (batch.batchSize > texts.size() ||
                             std::any_of(rows.begin(), rows.end(),
                                         [&](const std::vector<int32_t>& row) { return row.size() < batch.sequenceLength; }));
  if (needsPadding && !hasPadToken) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "padding.tokenId is required: the batch is padded to " + std::to_string(batch.sequenceLength) +
                            " over " + std::to_string(batch.batchSize) + " rows");
  }

  const size_t cells = batch.batchSize * batch.sequenceLength;
  batch.ids.assign(cells, padTokenId);
  batch.mask.assign(cells, 0);
  if (emitTypeIds) batch.typeIds.assign(cells, 0);
  batch.lengths.assign(batch.batchSize, 0);

  for (size_t b = 0; b < batch.batchSize; ++b) {
    const size_t base = b * batch.sequenceLength;
    if (b < rows.size()) {
      const std::vector<int32_t>& row = rows[b];
      std::copy(row.begin(), row.end(), batch.ids.begin() + static_cast<std::ptrdiff_t>(base));
      std::fill(batch.mask.begin() + static_cast<std::ptrdiff_t>(base),
                batch.mask.begin() + static_cast<std::ptrdiff_t>(base + row.size()), 1);
      batch.lengths[b] = static_cast<int32_t>(row.size());
    }
  }

  return batch;
}

#endif  // NITRO_ONNX_TEXT_HAS_TOKENIZERS

}  // namespace nitro::onnx::text
