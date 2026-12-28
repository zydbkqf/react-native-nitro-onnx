#include "ModelContract.hpp"

#include <algorithm>
#include <sstream>
#include <utility>

#include "TextErrors.hpp"

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;

namespace {

[[noreturn]] void configInvalid(const std::string& detail) {
  throw TextException(TextErrorCode::ConfigInvalid, detail);
}

[[noreturn]] void contractMismatch(const std::string& detail) {
  throw TextException(TextErrorCode::ModelContractMismatch, detail);
}

std::string joinedNames(const std::vector<core::TensorInfo>& list) {
  std::string out;
  for (const core::TensorInfo& info : list) {
    if (!out.empty()) out += ", ";
    out += info.name;
  }
  return out;
}

const core::TensorInfo* findTensor(const std::vector<core::TensorInfo>& list, const std::string& name,
                                   const char* role) {
  if (name.empty()) return nullptr;
  for (const core::TensorInfo& info : list) {
    if (info.name == name) {
      if (!info.isTensor) {
        contractMismatch(std::string(role) + " '" + name + "' is not a tensor");
      }
      return &info;
    }
  }
  contractMismatch(std::string(role) + " '" + name + "' does not exist in the model; known names: " +
                   joinedNames(list));
}

// Text inputs are integer ids; a graph that wants float ids is not a text model.
core::DType resolveIdDtype(const core::TensorInfo& info, const ModelConfig& config, const char* role) {
  if (info.dtype != core::DType::Int32 && info.dtype != core::DType::Int64) {
    contractMismatch(std::string(role) + " '" + info.name + "' has dtype " + core::toString(info.dtype) +
                     "; text models take int32/int64 ids");
  }
  auto it = config.dtypeOverride.find(info.name);
  if (it != config.dtypeOverride.end() && it->second != info.dtype) {
    contractMismatch(std::string(role) + " '" + info.name + "' is " + core::toString(info.dtype) +
                     " in metadata but dtypeOverride says " + core::toString(it->second));
  }
  return info.dtype;
}

// Outputs are read as float32 by the JS-facing result types; accepting float16
// would require a conversion path that P0 does not have.
void requireFloat32(const core::TensorInfo& info, const char* role) {
  if (info.dtype != core::DType::Float32) {
    contractMismatch(std::string(role) + " '" + info.name + "' has dtype " + core::toString(info.dtype) +
                     "; P0 reads float32 outputs only");
  }
}

size_t fixedExtent(int64_t extent) { return extent > 0 ? static_cast<size_t>(extent) : 0; }

void validateBatchAxis(std::int64_t extent, const ModelConfig& config, const std::string& role) {
  if (config.dynamicBatch) {
    if (extent > 0) {
      contractMismatch(std::string(role) + " declares a fixed batch of " + std::to_string(extent) +
                       " but dynamicBatch is true");
    }
    return;
  }
  if (extent <= 0) {
    contractMismatch(std::string(role) + " has a symbolic batch dimension but dynamicBatch is false");
  }
}
void validateSequenceAxis(std::int64_t extent, const ModelConfig& config, const std::string& role) {
  if (config.dynamicSequence) {
    if (extent > 0) {
      contractMismatch(std::string(role) + " declares a fixed sequence of " + std::to_string(extent) +
                       " but dynamicSequence is true");
    }
    return;
  }
  if (extent <= 0) {
    contractMismatch(std::string(role) + " has a symbolic sequence dimension but dynamicSequence is false");
  }
}

// Both tensors that carry a sequence dimension must agree with each other and
// with the declared axis kind, otherwise padding and mask arithmetic disagree.
void validateSequenceAgreement(const core::TensorInfo& inputIds, const std::vector<const core::TensorInfo*>& others) {
  const std::int64_t target = inputIds.shape[1];
  for (const core::TensorInfo* other : others) {
    if (other == nullptr) continue;
    if (other->shape[1] != target) {
      contractMismatch("input '" + other->name + "' has sequence " + std::to_string(other->shape[1]) +
                       " but '" + inputIds.name + "' has " + std::to_string(target));
    }
  }
}

std::string lowerAscii(const std::string& text) {
  std::string lowered = text;
  for (char& c : lowered) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return lowered;
}

// Exactly one entry may carry the name, whatever its position. Zero means the
// model does not declare it; two means a duplicate, which makes the column
// ambiguous - both are config errors rather than something to average over.
int labelIndex(const std::vector<std::string>& labels, const char* wanted) {
  int found = -1;
  int count = 0;
  for (size_t i = 0; i < labels.size(); ++i) {
    if (lowerAscii(labels[i]) == wanted) {
      found = static_cast<int>(i);
      ++count;
    }
  }
  if (count != 1) {
    configInvalid(std::string("task 'nli' needs exactly one id2label entry named '") + wanted +
                  "', found " + std::to_string(count));
  }
  return found;
}

void validateAttentionMask(const core::TensorInfo& mask, const core::TensorInfo& inputIds) {
  if (mask.shape.size() != 2) {
    contractMismatch("input '" + mask.name + "' must be rank 2 [batch, sequence]");
  }
  if (mask.shape[0] != inputIds.shape[0] || mask.shape[1] != inputIds.shape[1]) {
    contractMismatch("input '" + mask.name + "' must have the same [batch, sequence] as '" + inputIds.name + "'");
  }
}

}  // namespace

ModelContract resolveContract(const ModelConfig& config, const core::ModelMetadata& metadata) {
  ModelContract out;
  out.task = config.task;
  out.dynamicBatch = config.dynamicBatch;
  out.dynamicSequence = config.dynamicSequence;
  out.maxBatchSize = config.maxBatchSize;
  out.pooling = config.pooling;
  out.normalize = config.normalize;
  out.activation = config.activation;
  out.labelScheme = config.labelScheme;
  out.tagset = config.tagset;
  out.id2label = config.id2label;
  out.punctLabelMap = config.punctLabelMap;
  out.scoreMode = config.scoreMode;
  out.typeIdsMode = config.typeIdsMode;

  // §3.4: scoreMode is required for rerank and illegal anywhere else.
  if (config.task == TaskKind::Rerank) {
    if (!config.hasScoreMode) {
      configInvalid("task 'rerank' needs scoreMode ('logit' / 'sigmoid' / 'softmax1')");
    }
    if (config.typeIdsMode == TypeIdsMode::Zeros) {
      configInvalid("typeIds 'zeros' is not allowed for pair tasks; use 'auto' or 'none' (§3.1)");
    }
    if (config.pooling != Pooling::None) {
      configInvalid("pooling does not apply to task 'rerank'");
    }
  } else if (config.hasScoreMode) {
    configInvalid("scoreMode belongs to task 'rerank' only");
  }

  // §8.6: NLI is a pair task, so the same two rules apply, and the reference
  // side has to be explicit about which slot it occupies.
  if (config.task == TaskKind::Nli) {
    if (config.typeIdsMode == TypeIdsMode::Zeros) {
      configInvalid("typeIds 'zeros' is not allowed for pair tasks; use 'auto' or 'none' (§3.1)");
    }
    if (config.pooling != Pooling::None) {
      configInvalid("pooling does not apply to task 'nli'");
    }
    if (!config.tokenEmbeddings.empty() || !config.pooledEmbedding.empty()) {
      configInvalid("tokenEmbeddings / pooledEmbedding belong to task 'embedding' only");
    }
    if (!config.id2label.empty()) {
      // Resolved by name, not position: an MNLI checkpoint orders its columns
      // contradiction / neutral / entailment, a DeBERTa one does not. Reading
      // column 0 as entailment would silently invert every judgement.
      out.nliEntailment = labelIndex(config.id2label, "entailment");
      out.nliNeutral = labelIndex(config.id2label, "neutral");
      out.nliContradiction = labelIndex(config.id2label, "contradiction");
    }
  } else if (config.premiseSide.has_value()) {
    configInvalid("premiseSide belongs to task 'nli' only");
  }

  // Punctuation WordPiece variant: the checkpoint carries five raw classes that
  // remap through labelMap onto the frozen contract labels. An empty labelMap
  // keeps the legacy char-level path, whose four labels are checked generically.
  if (config.task == TaskKind::Punctuation && !config.punctLabelMap.empty()) {
    if (config.typeIdsMode != TypeIdsMode::None) {
      configInvalid("task 'punctuation' takes no type ids");
    }
    static const std::vector<std::string> kPunctLabels = {
        "none", "comma", "period", "question", "exclamation"};
    if (config.id2label != kPunctLabels) {
      configInvalid("task 'punctuation' labels must be the frozen "
                    "none/comma/period/question/exclamation in order");
    }
    if (config.punctLabelMap.size() != 5) {
      configInvalid("task 'punctuation' needs a 5-class labelMap");
    }
    for (const std::int32_t mapped : config.punctLabelMap) {
      if (mapped < 0 || mapped >= 5) {
        configInvalid("labelMap entries must be in the 0..4 label range");
      }
    }
  }

  out.premiseSide = config.task == TaskKind::Nli ? config.premiseSide.value_or(PremiseSide::First)
                                                 : PremiseSide::First;

  if (config.maxBatchSize < 1) {
    configInvalid("maxBatchSize must be at least 1");
  }
  if (config.inputIds.empty()) {
    configInvalid("inputs.inputIds is required");
  }

  // ---- text input: rank, axes, dtype -----------------------------------------
  const core::TensorInfo* inputIds = findTensor(metadata.inputs, config.inputIds, "input");
  if (inputIds->shape.size() != 2) {
    contractMismatch("input '" + inputIds->name + "' must be rank 2 [batch, sequence]");
  }
  validateBatchAxis(inputIds->shape[0], config, "input '" + inputIds->name + "'");
  validateSequenceAxis(inputIds->shape[1], config, "input '" + inputIds->name + "'");
  out.inputIds = inputIds->name;
  out.inputIdsDtype = resolveIdDtype(*inputIds, config, "input");

  // ---- optional attention mask / token types ---------------------------------
  const core::TensorInfo* attentionMask =
      findTensor(metadata.inputs, config.attentionMask, "input");
  if (attentionMask != nullptr) {
    validateAttentionMask(*attentionMask, *inputIds);
    out.attentionMask = attentionMask->name;
    out.attentionMaskDtype = resolveIdDtype(*attentionMask, config, "input");
  }

  const core::TensorInfo* typeIds = findTensor(metadata.inputs, config.typeIds, "input");
  if (typeIds != nullptr) {
    validateAttentionMask(*typeIds, *inputIds);
    out.typeIds = typeIds->name;
    out.typeIdsDtype = resolveIdDtype(*typeIds, config, "input");
  }

  // §3.1: the config and the graph must agree on whether token_type_ids exists.
  // The check is exact and case-sensitive — no aliases, no near-name matching.
  if (config.typeIdsMode == TypeIdsMode::None) {
    if (typeIds != nullptr && typeIds->name == "token_type_ids") {
      contractMismatch("the model declares 'token_type_ids' but typeIds is 'none'; use 'auto' or 'zeros'");
    }
  } else if (typeIds == nullptr) {
    configInvalid("typeIds '" + std::string(config.typeIdsMode == TypeIdsMode::Auto ? "auto" : "zeros") +
                  "' requires inputs.typeIds and a model that declares it");
  }

  validateSequenceAgreement(*inputIds, {attentionMask, typeIds});

  // A graph input nobody declared would be left unfilled; ONNX Runtime would
  // fail at run time with a much less readable message, so it is rejected here.
  size_t declaredInputs = 1 + (attentionMask != nullptr ? 1 : 0) + (typeIds != nullptr ? 1 : 0);
  if (metadata.inputs.size() != declaredInputs) {
    contractMismatch("the model has " + std::to_string(metadata.inputs.size()) +
                     " inputs but the config declares " + std::to_string(declaredInputs) + " (names: " +
                     joinedNames(metadata.inputs) + "); declare every text input, e.g. inputs.typeIds");
  }

  // ---- batch / sequence extents ---------------------------------------------
  out.fixedBatch = fixedExtent(inputIds->shape[0]);
  if (config.dynamicSequence) {
    if (config.maxSequenceLength == 0) {
      configInvalid("maxSequenceLength is required when dynamicSequence is true");
    }
    out.sequenceLength = config.maxSequenceLength;
  } else {
    out.sequenceLength = fixedExtent(inputIds->shape[1]);
    if (config.maxSequenceLength != 0 && config.maxSequenceLength < out.sequenceLength) {
      configInvalid("maxSequenceLength " + std::to_string(config.maxSequenceLength) +
                    " is smaller than the model's fixed sequence " + std::to_string(out.sequenceLength));
    }
  }

  // ---- task-specific outputs -------------------------------------------------
  const bool embedding = config.task == TaskKind::Embedding;
  if (!embedding) {
    if (!config.tokenEmbeddings.empty() || !config.pooledEmbedding.empty()) {
      configInvalid("tokenEmbeddings / pooledEmbedding belong to task 'embedding' only");
    }
  }

  if (embedding) {
    if (config.pooling == Pooling::None) {
      // Valid only together with a pooled output; the truth table decides below.
    }
    const bool hasTokens = !config.tokenEmbeddings.empty();
    const bool hasPooled = !config.pooledEmbedding.empty();
    if (!hasTokens && !hasPooled) {
      configInvalid("task 'embedding' needs tokenEmbeddings or pooledEmbedding");
    }
    // design §6.5 truth table: every cell but "pooled only + none" needs tokens.
    if (!hasTokens && config.pooling != Pooling::None) {
      configInvalid("pooling '" + std::string(config.pooling == Pooling::Cls ? "cls" : config.pooling == Pooling::Mean ? "mean" : "max") +
                    "' needs tokenEmbeddings; a pooled-only model must declare pooling 'none'");
    }
    if (hasTokens && config.pooling == Pooling::None && !hasPooled) {
      configInvalid("pooling must be explicit for a token-embedding model (design §6.5)");
    }
  }

  if (embedding) {
    if (config.maxBatchSize < 2) {
      configInvalid("task 'embedding' needs maxBatchSize >= 2 for similarity()");
    }
    if (!config.dynamicBatch && out.fixedBatch == 1) {
      configInvalid("the model has a fixed batch of 1, so similarity() cannot run two texts");
    }
  }

  if (embedding && !config.tokenEmbeddings.empty()) {
    const core::TensorInfo* info = findTensor(metadata.outputs, config.tokenEmbeddings, "output");
    if (info->shape.size() != 3) {
      contractMismatch("output '" + info->name + "' must be rank 3 [batch, sequence, hidden]");
    }
    requireFloat32(*info, "output");
    if (info->shape[0] > 0 && fixedExtent(info->shape[0]) != out.fixedBatch && !config.dynamicBatch) {
      contractMismatch("output '" + info->name + "' batch " + std::to_string(info->shape[0]) +
                       " disagrees with input batch " + std::to_string(out.fixedBatch));
    }
    if (info->shape[1] > 0 && fixedExtent(info->shape[1]) != out.sequenceLength && !config.dynamicSequence) {
      contractMismatch("output '" + info->name + "' sequence " + std::to_string(info->shape[1]) +
                       " disagrees with input sequence " + std::to_string(out.sequenceLength));
    }
    if (info->shape[2] <= 0) {
      contractMismatch("output '" + info->name + "' has a symbolic hidden dimension");
    }
    out.tokenEmbeddings = info->name;
  }

  if (embedding && !config.pooledEmbedding.empty()) {
    const core::TensorInfo* info = findTensor(metadata.outputs, config.pooledEmbedding, "output");
    if (info->shape.size() != 2) {
      contractMismatch("output '" + info->name + "' must be rank 2 [batch, hidden]");
    }
    requireFloat32(*info, "output");
    if (info->shape[1] <= 0) {
      contractMismatch("output '" + info->name + "' has a symbolic hidden dimension");
    }
    if (!config.tokenEmbeddings.empty()) {
      const core::TensorInfo* tokens = findTensor(metadata.outputs, config.tokenEmbeddings, "output");
      if (tokens->shape[2] > 0 && info->shape[1] > 0 && tokens->shape[2] != info->shape[1]) {
        contractMismatch("outputs '" + tokens->name + "' and '" + info->name + "' disagree on the hidden size");
      }
    }
    out.pooledEmbedding = info->name;
  }

  if (!embedding) {
    if (config.logits.empty()) {
      configInvalid("task needs outputs.logits");
    }
    const core::TensorInfo* info = findTensor(metadata.outputs, config.logits, "output");
    requireFloat32(*info, "output");
    if (config.task == TaskKind::Classification || config.task == TaskKind::Rerank ||
        config.task == TaskKind::Nli) {
      if (info->shape.size() != 2) {
        contractMismatch("classification output '" + info->name + "' must be rank 2 [batch, classes]");
      }
      if (info->shape[1] <= 0) {
        contractMismatch("classification output '" + info->name + "' has a symbolic class dimension");
      }
      if (config.task == TaskKind::Rerank) {
        // §3.4: C ∈ {1, 2}, and only one scoreMode fits each width. A symbolic
        // class dimension is re-checked on the first run.
        const std::int64_t classes = info->shape[1];
        if (classes > 0) {
          if (classes == 1 && config.scoreMode == ScoreMode::Softmax1) {
            configInvalid("scoreMode 'softmax1' needs C == 2, the model has C == 1");
          }
          if (classes == 2 && config.scoreMode != ScoreMode::Softmax1) {
            configInvalid("scoreMode '" + std::string(config.scoreMode == ScoreMode::Logit ? "logit" : "sigmoid") +
                          "' needs C == 1, the model has C == 2");
          }
          if (classes != 1 && classes != 2) {
            contractMismatch("task 'rerank' needs C ∈ {1, 2}, the model has C = " + std::to_string(classes));
          }
        }
      }
      if (config.task == TaskKind::Nli) {
        // §8.3 reads exactly three columns - entailment, neutral, contradiction.
        // A 2- or 4-class head is a different task wearing the same name, so it
        // is rejected rather than reduced.
        const std::int64_t classes = info->shape[1];
        if (classes > 0 && classes != 3) {
          contractMismatch("task 'nli' needs C == 3 (entailment / neutral / contradiction), the model has C = " +
                           std::to_string(classes));
        }
        if (config.id2label.empty()) {
          configInvalid("task 'nli' needs id2label naming the three columns; their order differs between checkpoints");
        }
      }
      if (!config.id2label.empty() && fixedExtent(info->shape[1]) != config.id2label.size()) {
        contractMismatch("output '" + info->name + "' has " + std::to_string(info->shape[1]) +
                         " classes but id2label has " + std::to_string(config.id2label.size()));
      }
    } else {
      if (info->shape.size() != 3) {
        contractMismatch("token-level output '" + info->name + "' must be rank 3 [batch, sequence, classes]");
      }
      if (info->shape[0] > 0 && fixedExtent(info->shape[0]) != out.fixedBatch && !config.dynamicBatch) {
        contractMismatch("output '" + info->name + "' batch " + std::to_string(info->shape[0]) +
                         " disagrees with input batch " + std::to_string(out.fixedBatch));
      }
      if (info->shape[1] > 0 && fixedExtent(info->shape[1]) != out.sequenceLength && !config.dynamicSequence) {
        contractMismatch("output '" + info->name + "' sequence " + std::to_string(info->shape[1]) +
                         " disagrees with input sequence " + std::to_string(out.sequenceLength));
      }
      if (info->shape[2] <= 0) {
        contractMismatch("output '" + info->name + "' has a symbolic class dimension");
      }
      if (config.id2label.empty()) {
        configInvalid("task needs id2label");
      }
      if (fixedExtent(info->shape[2]) != config.id2label.size()) {
        contractMismatch("output '" + info->name + "' has " + std::to_string(info->shape[2]) +
                         " classes but id2label has " + std::to_string(config.id2label.size()));
      }
    }
    out.logits = info->name;
  }

  return out;
}

void validatePaddingTokenId(const ModelConfig& config, size_t vocabSize) {
  if (!config.hasPadToken) return;
  if (vocabSize == 0) return;
  if (config.padTokenId < 0 || static_cast<size_t>(config.padTokenId) >= vocabSize) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "padding.tokenId " + std::to_string(config.padTokenId) +
                            " is outside the tokenizer vocabulary of " + std::to_string(vocabSize) +
                            " entries");
  }
}

}  // namespace nitro::onnx::text
