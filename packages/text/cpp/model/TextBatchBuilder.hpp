#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "ModelContract.hpp"

namespace nitro::onnx::text {

// Forward declared so this header also compiles in builds without the
// tokenizer component; only the text entry needs the full adapter.
class TokenizerAdapter;
struct TokenizedSequence;

// One rectangular batch ready to be copied into input tensors. `ids` and `mask`
// are row-major [batchSize, sequenceLength]; rows past `texts.size()` are
// padding rows for a fixed-batch model.
struct TextBatch {
  std::vector<int32_t> ids;
  std::vector<uint8_t> mask;
  std::vector<int32_t> typeIds;
  std::vector<int32_t> lengths;
  size_t batchSize = 0;
  size_t sequenceLength = 0;
  // How many rows carry real text; the rest are pad rows from a fixed batch.
  size_t textCount = 0;
};

// Encodes `texts` (each already carrying its prefix) and pads them to the
// contract's rectangle. Throws TextException per design §8.11:
// INPUT_TOO_LONG when truncation is off and a row exceeds the cap, BATCH_TOO_LARGE
// when a caller exceeds maxBatchSize or the fixed batch, CONFIG_INVALID when
// padding is needed but no pad id was configured.
/**
 * Same rectangle, but from sequences the caller already encoded. Token
 * classification needs this because completeness (§4.3) requires comparing a
 * truncated encoding against an untruncated one, so the engine cannot let the
 * builder encode on its own.
 */
TextBatch buildTextBatchFromSequences(const ModelContract& contract,
                                      const std::vector<TokenizedSequence>& sequences, int32_t padTokenId,
                                      bool hasPadToken, bool emitTypeIds);

/**
 * Rectangle from caller-supplied ids (builds without the tokenizer component).
 * Rows must all be the same length — within-row padding is the caller's job —
 * but a fixed-batch model still gets masked pad rows appended, filled with the
 * configured pad token rather than 0.
 */
TextBatch buildBatchFromIds(const ModelContract& contract, const std::vector<std::vector<std::int32_t>>& ids,
                            const std::vector<std::vector<std::uint8_t>>* attentionMask,
                            int32_t padTokenId, bool hasPadToken, bool emitTypeIds);

TextBatch buildTextBatch(const TokenizerAdapter& adapter, const ModelContract& contract,
                         const std::vector<std::string>& texts, const std::string& prefix,
                         int32_t padTokenId, bool hasPadToken, bool emitTypeIds);

}  // namespace nitro::onnx::text
