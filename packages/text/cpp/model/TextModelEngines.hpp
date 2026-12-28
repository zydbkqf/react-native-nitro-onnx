#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ModelContract.hpp"
#include "base/utf8_offset.hpp"
#include "TextBatchBuilder.hpp"
#include "TokenDecoding.hpp"
#include "EnginePostProcess.hpp"

#include "nitro_onnx/session/native_session.hpp"
#include "AdapterPtr.hpp"

namespace nitro::onnx::text {

struct EmbeddingOutput {
  std::vector<float> values;  // count * dimension, row-major
  size_t count = 0;
  size_t dimension = 0;
};

// Re-exported through the post-process seam so callers that hold the engine
// header still see the same type.
using LabelScore = ::nitro::onnx::text::LabelScore;

struct ClassifyOutcome {
  // One entry per real input; rows ahead of the fixed batch are dropped again.
  std::vector<std::vector<LabelScore>> rows;
  bool isProbability = false;
};

// Task 'embedding' (design §8.2). Owns the session, the tokenizer and the
// contract; the Nitro object above it only manages lifecycle and promises.
class TextEncoderEngine {
 public:
  static std::shared_ptr<TextEncoderEngine> create(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                                                   AdapterPtr adapter,
                                                   ModelContract contract, ModelConfig config);

  EmbeddingOutput encode(const std::vector<std::string>& texts, const std::string& prefix);

  // Same run, caller-supplied ids: no tokenizer involved, rows must be equal
  // length (attention mask optional, absent = all ones).
  EmbeddingOutput encodeIds(const std::vector<std::vector<std::int32_t>>& ids,
                            const std::vector<std::vector<std::uint8_t>>* attentionMask);

  // Both texts travel in one run (design §8.2): a fixed-batch-2 model has to
  // accept them together or not at all.
  double similarity(const std::string& a, const std::string& b, const std::string& prefixA,
                    const std::string& prefixB);

  // Node-level per-EP evidence; finishes profiling first (idempotent).
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

 private:
  TextEncoderEngine(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                    AdapterPtr adapter, ModelContract contract, ModelConfig config);

  // Shared body of encode() and similarity(): one batch, one run, one [N, H].
  EmbeddingOutput runBatch(const std::vector<std::string>& texts, const std::string& prefix);
  EmbeddingOutput runRectangle(const TextBatch& batch);

  std::shared_ptr<::nitro_onnx::session::NativeSession> session_;
  AdapterPtr adapter_;
  ModelContract contract_;
  ModelConfig config_;
  size_t dimension_ = 0;
};

// Tasks 'classification' (and the shared numeric path of ner / pos, which need
// a sequence-level decoder P0 does not ship yet).
class TextClassifierEngine {
 public:
  static std::shared_ptr<TextClassifierEngine> create(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                                                      AdapterPtr adapter,
                                                      ModelContract contract, ModelConfig config);

  ClassifyOutcome classify(const std::vector<std::string>& texts, size_t topK, bool all);

  ClassifyOutcome classifyIds(const std::vector<std::vector<std::int32_t>>& ids,
                              const std::vector<std::vector<std::uint8_t>>* attentionMask, size_t topK, bool all);

  // Node-level per-EP evidence; finishes profiling first (idempotent).
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

 private:
  TextClassifierEngine(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                       AdapterPtr adapter, ModelContract contract, ModelConfig config);

  ClassifyOutcome applyBatch(const TextBatch& batch, size_t topK, bool all);

  std::shared_ptr<::nitro_onnx::session::NativeSession> session_;
  AdapterPtr adapter_;
  ModelContract contract_;
  ModelConfig config_;
};

/** Logits aggregation over the subwords of one word (design §8.4). Re-exported
 * from the post-process seam; kept here so the engine header keeps the name. */
using NerAggregation = ::nitro::onnx::text::NerAggregation;

// Tasks 'ner' and 'pos' share this engine: both are token classification and
// both need word completeness, they only differ in what the object does with
// the word-level result (BIO decoding vs. one tag per word).
class TextTokenEngine {
 public:
  static std::shared_ptr<TextTokenEngine> create(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                                                 AdapterPtr adapter, ModelContract contract,
                                                 ModelConfig config, size_t truncationLimit);

  std::vector<std::vector<WordPrediction>> predict(const std::vector<std::string>& texts, NerAggregation aggregation);

  // Ids entry point: ner / pos still need word boundaries and the original
  // text (results are UTF-16 slices), so the caller supplies both.
  std::vector<std::vector<WordPrediction>> predictFromIds(
      const std::vector<std::vector<std::int32_t>>& ids,
      const std::vector<std::vector<std::uint8_t>>* attentionMask,
      const std::vector<std::vector<std::int32_t>>& wordIds,
      const std::vector<std::vector<Utf16Span>>& offsets, const std::vector<std::string>& texts,
      NerAggregation aggregation);

  // Node-level per-EP evidence; finishes profiling first (idempotent).
  std::vector<::nitro_onnx::core::ExecutionEvidence> executionEvidence() const;

 private:
  // One row of already-tokenized positions, shared by the two entry points.
  struct RowTokens {
    size_t length = 0;
    const std::vector<std::int32_t>* wordIds = nullptr;
    const std::vector<Utf16Span>* offsets = nullptr;
    const std::vector<std::uint8_t>* specialMask = nullptr;
    std::vector<std::int32_t> incompleteIds;
    const std::string* text = nullptr;
  };

  std::vector<std::vector<WordPrediction>> runRows(const TextBatch& batch, const std::vector<RowTokens>& rows,
                                                   NerAggregation aggregation);

  TextTokenEngine(std::shared_ptr<::nitro_onnx::session::NativeSession> session,
                  AdapterPtr adapter, ModelContract contract, ModelConfig config,
                  size_t truncationLimit);

  // One full encode per text to know every word's subword span, then the
  // truncated encode that actually feeds the model (§4.3).
  TokenizedSequence encodeFull(const std::string& text);
  TokenizedSequence encodeWindow(const std::string& text);

  std::shared_ptr<::nitro_onnx::session::NativeSession> session_;
  AdapterPtr adapter_;
  ModelContract contract_;
  ModelConfig config_;
  size_t truncationLimit_ = 0;
};

}  // namespace nitro::onnx::text
