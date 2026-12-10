#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "nitro_onnx/core/dtype.hpp"
#include "nitro_onnx/core/metadata.hpp"

namespace nitro::onnx::text {

// Plain description of one loaded model task. The nitro-generated config type
// lives in the object layer; the engines and the pure tests only see this, so
// the contract checks can run without NitroModules or ONNX Runtime.
enum class TaskKind { Embedding, Classification, Ner, Pos };

enum class Pooling { Cls, Mean, Max, None };

enum class Activation { None, Softmax, Sigmoid };

/** NER tag scheme; `bio` tolerates BIOES tags as well (design §8.11). */
enum class NerLabelScheme { Bio, Bioes };

enum class PosScheme { Ud, Penn };

struct ModelConfig {
  TaskKind task = TaskKind::Embedding;

  // Tensor names, empty means "not declared for this task".
  std::string inputIds;
  std::string attentionMask;
  std::string typeIds;
  std::string tokenEmbeddings;
  std::string pooledEmbedding;
  std::string logits;

  Pooling pooling = Pooling::None;
  bool normalize = true;

  std::string prefixDefault;
  std::string prefixQuery;
  std::string prefixPassage;

  std::vector<std::string> id2label;
  Activation activation = Activation::Softmax;
  NerLabelScheme labelScheme = NerLabelScheme::Bio;
  PosScheme tagset = PosScheme::Ud;

  // Model-level truncation. Absent means "inherit whatever the tokenizer uses"
  // (design §6.2: the tokenizer supplies the default, the model may be stricter).
  std::optional<bool> truncate;

  // Declared by the caller; 0 means "not declared". The effective cap lives in
  // ModelContract, because a fixed model dictates it from metadata.
  size_t maxSequenceLength = 0;
  size_t maxBatchSize = 1;
  bool dynamicBatch = true;
  bool dynamicSequence = true;

  // Only entries that matter for this task's inputs are consulted.
  std::map<std::string, ::nitro_onnx::core::DType> dtypeOverride;

  // Padding is the model task's business here, so the id travels with the
  // config rather than from the tokenizer object.
  bool hasPadToken = false;
  std::int32_t padTokenId = 0;
};

// What the metadata and the config agreed on. Every run uses this and never
// re-reads the config: the shape decisions were made once at load (design §6.4).
struct ModelContract {
  TaskKind task = TaskKind::Embedding;

  bool dynamicBatch = true;
  bool dynamicSequence = true;
  // 0 when the batch dimension is symbolic; otherwise the exact extent.
  size_t fixedBatch = 0;
  // Always usable: the fixed sequence extent, or the declared maximum.
  size_t sequenceLength = 0;
  size_t maxBatchSize = 1;

  std::string inputIds;
  std::string attentionMask;
  std::string typeIds;

  std::string tokenEmbeddings;
  std::string pooledEmbedding;
  std::string logits;

  Pooling pooling = Pooling::None;
  bool normalize = true;
  Activation activation = Activation::Softmax;
  NerLabelScheme labelScheme = NerLabelScheme::Bio;
  PosScheme tagset = PosScheme::Ud;
  std::vector<std::string> id2label;

  // Input dtypes ONNX Runtime declared for the tensors this task feeds.
  ::nitro_onnx::core::DType inputIdsDtype = ::nitro_onnx::core::DType::Int64;
  ::nitro_onnx::core::DType attentionMaskDtype = ::nitro_onnx::core::DType::Int64;
  ::nitro_onnx::core::DType typeIdsDtype = ::nitro_onnx::core::DType::Int64;

  // True when the model's text input carries a fixed sequence extent, so every
  // run must pad up to it.
  bool fixedSequence() const { return !dynamicSequence; }
};

// Applies design §6.4 / §6.5 to the pair (config, model metadata). Throws
// TextException(CONFIG_INVALID) for a config that contradicts itself and
// TextException(MODEL_CONTRACT_MISMATCH) for a config that contradicts the model.
ModelContract resolveContract(const ModelConfig& config, const ::nitro_onnx::core::ModelMetadata& metadata);

}  // namespace nitro::onnx::text
