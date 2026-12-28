#pragma once

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "nitro_onnx/core/dtype.hpp"
#include "nitro_onnx/core/ep.hpp"
#include "nitro_onnx/core/metadata.hpp"

namespace nitro::onnx::text {

// An EP the host requested but the text guard dropped before session creation
// (e.g. XNNPACK on Transformer/quantized text graphs). `reason` is a stable
// machine-readable tag so the future provider-info report / diagnostics can
// say why a requested EP did not run. Kept native side; does not reach JS yet.
struct ExcludedProvider {
  std::string name;
  std::string reason;
};

// Plain description of one loaded model task. The nitro-generated config type
// lives in the object layer; the engines and the pure tests only see this, so
// the contract checks can run without NitroModules or ONNX Runtime.
enum class TaskKind { Embedding, Classification, Ner, Pos, Punctuation, Rerank, Nli };

/** §3.1: `auto` passes the tokenizer's ids through, `zeros` synthesises all 0. */
enum class TypeIdsMode { None, Zeros, Auto };

/** §3.4 `scoreMode`; only `Logit` says the score is raw. */
enum class ScoreMode { Logit, Sigmoid, Softmax1 };

enum class Pooling { Cls, Mean, Max, None };

enum class Activation { None, Softmax, Sigmoid };

/** §8.6: which side of the pair carries the reference. The answer side has to
 * be the droppable one, so a policy stated as "truncate the second slot" would
 * protect the wrong text in one of the two directions. */
enum class PremiseSide { First, Second };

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

  TypeIdsMode typeIdsMode = TypeIdsMode::None;
  /** `scoreMode` is optional in the config, so presence is tracked separately. */
  bool hasScoreMode = false;
  ScoreMode scoreMode = ScoreMode::Logit;

  std::string prefixDefault;
  std::string prefixQuery;
  std::string prefixPassage;

  std::vector<std::string> id2label;
  Activation activation = Activation::Softmax;
  NerLabelScheme labelScheme = NerLabelScheme::Bio;
  PosScheme tagset = PosScheme::Ud;

  // Punctuation WordPiece variant only: raw checkpoint class -> frozen contract
  // label id. Empty keeps the legacy char-level path. Five entries, each in 0..4.
  std::vector<std::int32_t> punctLabelMap;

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

  /** `task: nli` only; absent means First. */
  std::optional<PremiseSide> premiseSide;

  // Ordered EP preferences for the session. Empty means CPU only, matching the
  // core default. Built from the spec's executionProviders list, then the
  // `provider` shorthand when the list is empty.
  std::vector<::nitro_onnx::core::EpPreference> executionProviders;

  // Session thread counts. 0 keeps the ONNX Runtime default; negative values are
  // rejected at the spec-to-config conversion before this struct is built.
  int intraOpThreads = 0;
  int interOpThreads = 0;

  // Optional profiling trace prefix; absent/empty keeps profiling off.
  std::optional<std::string> profilingFilePrefix;

  // EPs the host requested but the text guard dropped before session creation
  // (e.g. XNNPACK on Transformer/quantized text graphs). Kept native side for
  // a future provider-info report; does not reach JS yet.
  std::vector<ExcludedProvider> excludedProviders;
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

  TypeIdsMode typeIdsMode = TypeIdsMode::None;
  ScoreMode scoreMode = ScoreMode::Logit;
  Activation activation = Activation::Softmax;
  NerLabelScheme labelScheme = NerLabelScheme::Bio;
  PosScheme tagset = PosScheme::Ud;
  std::vector<std::string> id2label;

  // Resolved copy of ModelConfig::punctLabelMap for the WordPiece variant.
  std::vector<std::int32_t> punctLabelMap;

  /** Resolved from ModelConfig; First when the config said nothing. */
  PremiseSide premiseSide = PremiseSide::First;

  // §8.3: the three NLI columns, resolved by name at load. A model that does
  // not declare all three is rejected rather than guessed at.
  int nliEntailment = -1;
  int nliNeutral = -1;
  int nliContradiction = -1;

  // Input dtypes ONNX Runtime declared for the tensors this task feeds.
  ::nitro_onnx::core::DType inputIdsDtype = ::nitro_onnx::core::DType::Int64;
  ::nitro_onnx::core::DType attentionMaskDtype = ::nitro_onnx::core::DType::Int64;
  ::nitro_onnx::core::DType typeIdsDtype = ::nitro_onnx::core::DType::Int64;

  // True when the model's text input carries a fixed sequence extent, so every
  // run must pad up to it.
  bool fixedSequence() const { return !dynamicSequence; }

  /** §3.4: raw logits are the only non-probability scale. */
  bool isProbability() const { return scoreMode != ScoreMode::Logit; }
};

// Applies design §6.4 / §6.5 to the pair (config, model metadata). Throws
// TextException(CONFIG_INVALID) for a config that contradicts itself and
// TextException(MODEL_CONTRACT_MISMATCH) for a config that contradicts the model.
ModelContract resolveContract(const ModelConfig& config, const ::nitro_onnx::core::ModelMetadata& metadata);

// Padding ids live in the tokenizer vocabulary, which `resolveContract` never
// sees. An out-of-range id can only fail deep inside the runtime, so it is
// rejected at load instead. Any in-vocabulary id is legal, EOS included: models
// that pad with EOS just pass their EOS id here.
void validatePaddingTokenId(const ModelConfig& config, size_t vocabSize);

}  // namespace nitro::onnx::text
