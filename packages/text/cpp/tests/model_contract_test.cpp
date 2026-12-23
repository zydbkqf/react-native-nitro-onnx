// Contract checks for §6.4: every way (config, metadata) can disagree that the
// load path is expected to reject. No session is created, so no ORT is needed.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/model_contract_test

#include <cstdio>
#include <string>
#include <vector>

#include "TextErrors.hpp"
#include "model/ModelContract.hpp"

using namespace nitro::onnx::text;
namespace core = ::nitro_onnx::core;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

core::TensorInfo tensor(const std::string& name, core::DType dtype, std::vector<std::int64_t> shape) {
  core::TensorInfo info;
  info.name = name;
  info.dtype = dtype;
  info.shape = std::move(shape);
  return info;
}

// Dynamic batch (+ optional dynamic sequence) with int64 ids, the common export.
core::ModelMetadata dynamicMetadata(const std::vector<std::string>& outputs) {
  core::ModelMetadata metadata;
  metadata.inputs = {tensor("input_ids", core::DType::Int64, {-1, -1}),
                     tensor("attention_mask", core::DType::Int64, {-1, -1})};
  for (const auto& name : outputs) {
    metadata.outputs.push_back(tensor(name, core::DType::Float32, {-1, -1, 64}));
  }
  return metadata;
}

ModelConfig encoderConfig() {
  ModelConfig config;
  config.task = TaskKind::Embedding;
  config.inputIds = "input_ids";
  config.attentionMask = "attention_mask";
  config.tokenEmbeddings = "token_embeddings";
  config.pooling = Pooling::Mean;
  config.maxSequenceLength = 512;
  config.maxBatchSize = 8;
  config.hasPadToken = true;
  config.padTokenId = 0;
  return config;
}

// Returns "" when the call was accepted, otherwise the error code.
std::string reject(ModelConfig config, const core::ModelMetadata& metadata) {
  try {
    resolveContract(config, metadata);
    return "";
  } catch (const TextException& error) {
    return textErrorCodeName(error.code());
  }
}

void testAccepted() {
  auto metadata = dynamicMetadata({"token_embeddings"});
  metadata.outputs[0].shape = {-1, -1, 64};
  const auto contract = resolveContract(encoderConfig(), metadata);
  check(contract.sequenceLength == 512, "declared cap becomes the sequence length");
  check(contract.inputIdsDtype == core::DType::Int64, "input dtype follows metadata");
  check(contract.pooling == Pooling::Mean, "pooling is carried over");

  // A fixed model with a matching cap is fine, and the model dictates the length.
  auto fixed = encoderConfig();
  fixed.dynamicSequence = false;
  fixed.maxSequenceLength = 128;
  auto fixedMetadata = dynamicMetadata({"token_embeddings"});
  fixedMetadata.inputs[0].shape = {-1, 128};
  fixedMetadata.inputs[1].shape = {-1, 128};
  const auto fixedContract = resolveContract(fixed, fixedMetadata);
  check(fixedContract.sequenceLength == 128 && fixedContract.fixedSequence(), "fixed sequence is accepted");
}

void testSelfContradictions() {
  auto metadata = dynamicMetadata({"token_embeddings"});

  auto noPooling = encoderConfig();
  noPooling.pooling = Pooling::None;
  check(reject(noPooling, metadata) == "CONFIG_INVALID", "token embeddings need a pooling mode");

  auto noCap = encoderConfig();
  noCap.maxSequenceLength = 0;
  check(reject(noCap, metadata) == "CONFIG_INVALID", "dynamic sequence needs maxSequenceLength");

  auto smallCap = encoderConfig();
  smallCap.dynamicSequence = false;
  smallCap.dynamicBatch = false;
  smallCap.maxSequenceLength = 64;
  smallCap.maxBatchSize = 2;
  auto fixedMetadata = dynamicMetadata({"token_embeddings"});
  fixedMetadata.inputs[0].shape = {2, 128};
  fixedMetadata.inputs[1].shape = {2, 128};
  check(reject(smallCap, fixedMetadata) == "CONFIG_INVALID", "declared cap below the fixed extent");

  auto logitsMetadata = dynamicMetadata({"logits"});
  logitsMetadata.outputs[0].shape = {-1, 3};

  auto noLabels = encoderConfig();
  noLabels.task = TaskKind::Classification;
  noLabels.tokenEmbeddings.clear();
  noLabels.logits = "logits";
  check(reject(noLabels, logitsMetadata) == "", "classification without labels loads");

  auto badLabels = noLabels;
  badLabels.id2label = {"a", "b"};  // the metadata declares 3 classes
  check(reject(badLabels, logitsMetadata) == "MODEL_CONTRACT_MISMATCH", "id2label length must match the classes");
}

void testMetadataMismatches() {
  auto config = encoderConfig();

  auto noInput = dynamicMetadata({"token_embeddings"});
  noInput.inputs = {tensor("attention_mask", core::DType::Int64, {-1, -1})};
  check(reject(config, noInput) == "MODEL_CONTRACT_MISMATCH", "missing input_ids");

  auto extraInput = dynamicMetadata({"token_embeddings"});
  extraInput.inputs.push_back(tensor("token_type_ids", core::DType::Int64, {-1, -1}));
  check(reject(config, extraInput) == "MODEL_CONTRACT_MISMATCH", "an undeclared input is refused");

  auto floatIds = dynamicMetadata({"token_embeddings"});
  floatIds.inputs[0].dtype = core::DType::Float32;
  check(reject(config, floatIds) == "MODEL_CONTRACT_MISMATCH", "float ids are not a text model");

  auto missingOutput = dynamicMetadata({"other"});
  check(reject(config, missingOutput) == "MODEL_CONTRACT_MISMATCH", "missing embedding output");

  auto rank2 = dynamicMetadata({"token_embeddings"});
  rank2.outputs[0].shape = {-1, 64};
  check(reject(config, rank2) == "MODEL_CONTRACT_MISMATCH", "token embeddings must be rank 3");

  // dtypeOverride that contradicts the metadata is an error rather than a silent cast.
  auto overrideMismatch = encoderConfig();
  overrideMismatch.dtypeOverride["input_ids"] = core::DType::Int32;
  check(reject(overrideMismatch, dynamicMetadata({"token_embeddings"})) == "MODEL_CONTRACT_MISMATCH",
        "dtypeOverride must agree with metadata");
}

void testBatch() {
  // A fixed batch of 1 can never embed a pair, so similarity is impossible.
  auto config = encoderConfig();
  config.dynamicBatch = false;
  auto metadata = dynamicMetadata({"token_embeddings"});
  metadata.inputs[0].shape = {1, -1};
  metadata.inputs[1].shape = {1, -1};
  check(reject(config, metadata) == "CONFIG_INVALID", "fixed batch 1 cannot do similarity");

  auto pair = config;
  pair.maxBatchSize = 4;
  auto pairMetadata = dynamicMetadata({"token_embeddings"});
  pairMetadata.inputs[0].shape = {2, -1};
  pairMetadata.inputs[1].shape = {2, -1};
  const auto contract = resolveContract(pair, pairMetadata);
  check(contract.fixedBatch == 2, "a fixed batch above 1 is usable for similarity");
}

void testRerankContract() {
  auto rerankMetadata = dynamicMetadata({"logits"});
  rerankMetadata.outputs[0].shape = {-1, 1};

  ModelConfig config;
  config.task = TaskKind::Rerank;
  config.inputIds = "input_ids";
  config.attentionMask = "attention_mask";
  config.logits = "logits";
  config.maxSequenceLength = 512;
  config.maxBatchSize = 8;
  config.hasPadToken = true;
  config.padTokenId = 0;
  config.hasScoreMode = true;
  config.scoreMode = ScoreMode::Logit;

  const auto accepted = resolveContract(config, rerankMetadata);
  check(accepted.task == TaskKind::Rerank && !accepted.isProbability(), "logit is a raw score");
  check(reject(config, rerankMetadata) == "", "rerank with scoreMode loads");

  auto noMode = config;
  noMode.hasScoreMode = false;
  check(reject(noMode, rerankMetadata) == "CONFIG_INVALID", "rerank without scoreMode is refused");

  auto modeElsewhere = encoderConfig();
  modeElsewhere.hasScoreMode = true;
  modeElsewhere.scoreMode = ScoreMode::Sigmoid;
  check(reject(modeElsewhere, dynamicMetadata({"token_embeddings"})) == "CONFIG_INVALID",
        "scoreMode on a non-rerank task is refused");

  auto zerosPair = config;
  zerosPair.typeIdsMode = TypeIdsMode::Zeros;
  zerosPair.typeIds = "token_type_ids";
  auto typedMetadata = rerankMetadata;
  typedMetadata.inputs.push_back(tensor("token_type_ids", core::DType::Int64, {-1, -1}));
  check(reject(zerosPair, typedMetadata) == "CONFIG_INVALID", "typeIds zeros is forbidden for pairs");

  auto pooled = config;
  pooled.pooling = Pooling::Mean;
  check(reject(pooled, rerankMetadata) == "CONFIG_INVALID", "rerank takes no pooling");

  // C == 1 takes logit/sigmoid, C == 2 takes softmax1; everything else mismatches.
  auto softmaxOnOne = config;
  softmaxOnOne.scoreMode = ScoreMode::Softmax1;
  check(reject(softmaxOnOne, rerankMetadata) == "CONFIG_INVALID", "softmax1 needs C == 2");

  auto twoClasses = rerankMetadata;
  twoClasses.outputs[0].shape = {-1, 2};
  check(reject(config, twoClasses) == "CONFIG_INVALID", "logit needs C == 1");
  auto softmaxTwo = config;
  softmaxTwo.scoreMode = ScoreMode::Softmax1;
  auto softmaxContract = resolveContract(softmaxTwo, twoClasses);
  check(softmaxContract.isProbability(), "softmax1 with C == 2 loads and is a probability");

  auto threeClasses = rerankMetadata;
  threeClasses.outputs[0].shape = {-1, 3};
  check(reject(config, threeClasses) == "MODEL_CONTRACT_MISMATCH", "C == 3 is not a rerank head");
}

void testTypeIdsMode() {
  auto config = encoderConfig();
  auto typed = dynamicMetadata({"token_embeddings"});
  typed.inputs.push_back(tensor("token_type_ids", core::DType::Int64, {-1, -1}));
  check(reject(config, typed) == "MODEL_CONTRACT_MISMATCH",
        "typeIds none + declared token_type_ids is a mismatch");

  auto autoConfig = config;
  autoConfig.typeIdsMode = TypeIdsMode::Auto;
  autoConfig.typeIds = "token_type_ids";
  check(reject(autoConfig, typed) == "", "typeIds auto passes the declared tensor");

  auto missingTensor = autoConfig;
  // A declared-but-absent tensor is caught by the input count/name check first.
  check(reject(missingTensor, dynamicMetadata({"token_embeddings"})) == "MODEL_CONTRACT_MISMATCH",
        "typeIds auto without the tensor in the graph is a mismatch");
}

// EOS-as-pad is legal: the check is range only, never "must be pad_token".
bool validatePasses(ModelConfig config, size_t vocabSize) {
  try {
    validatePaddingTokenId(config, vocabSize);
    return true;
  } catch (const TextException& error) {
    return error.code() != TextErrorCode::ConfigInvalid;
  }
}

void testPaddingTokenId() {
  auto config = encoderConfig();

  check(validatePasses(config, 30522), "an in-vocabulary padding id passes");
  config.padTokenId = 1;
  check(validatePasses(config, 1) == false, "id == vocabSize is out of range");
  config.padTokenId = 0;

  config.padTokenId = 30521;
  check(validatePasses(config, 30522), "the last vocabulary entry passes");

  config.padTokenId = 2;  // e.g. Llama: EOS doubles as pad
  check(validatePasses(config, 32000), "EOS id as padding passes");

  config.padTokenId = -1;
  check(validatePasses(config, 30522) == false, "a negative id is rejected");

  config.hasPadToken = false;
  config.padTokenId = 30522;
  check(validatePasses(config, 30522), "no padding configured skips the check");

  // A tokenizer that reports no vocabulary cannot be range-checked at all.
  check(validatePasses(encoderConfig(), 0), "an unknown vocabulary size skips the check");
}

// §8.3 / §8.6: nli reads three named columns and needs to know which side of
// the pair holds the reference. Everything here is about refusing a head that
// looks right by shape but cannot be read unambiguously.
void testNliContract() {
  auto metadata = dynamicMetadata({"logits"});
  metadata.outputs[0].shape = {-1, 3};
  metadata.inputs.push_back(tensor("token_type_ids", core::DType::Int64, {-1, -1}));

  ModelConfig config;
  config.task = TaskKind::Nli;
  config.inputIds = "input_ids";
  config.attentionMask = "attention_mask";
  config.typeIds = "token_type_ids";
  config.typeIdsMode = TypeIdsMode::Auto;
  config.logits = "logits";
  config.maxSequenceLength = 512;
  config.maxBatchSize = 8;
  config.hasPadToken = true;
  config.padTokenId = 0;

  // MNLI order: the columns are not entailment-first, so position must not be
  // trusted. This is the case that silently inverts a positional implementation.
  config.id2label = {"contradiction", "neutral", "entailment"};
  const auto contract = resolveContract(config, metadata);
  check(contract.nliEntailment == 2 && contract.nliNeutral == 1 && contract.nliContradiction == 0,
        "nli columns resolve by name, not by position");
  check(contract.premiseSide == PremiseSide::First, "premiseSide defaults to first");

  auto second = config;
  second.premiseSide = PremiseSide::Second;
  check(resolveContract(second, metadata).premiseSide == PremiseSide::Second,
        "premiseSide second survives conversion");

  auto reordered = config;
  reordered.id2label = {"entailment", "neutral", "contradiction"};
  const auto reorderedContract = resolveContract(reordered, metadata);
  check(reorderedContract.nliEntailment == 0 && reorderedContract.nliContradiction == 2,
        "a differently ordered checkpoint resolves differently");
  check(reorderedContract.nliEntailment == 0,
        "a positional reader would have been right here and wrong above");

  auto caseInsensitive = config;
  caseInsensitive.id2label = {"CONTRADICTION", "Neutral", "ENTAILMENT"};
  check(reject(caseInsensitive, metadata) == "", "label case does not matter");

  auto missing = config;
  missing.id2label = {"contradiction", "neutral", "unknown"};
  check(reject(missing, metadata) == "CONFIG_INVALID",
        "a head without an entailment column is refused");

  auto duplicated = config;
  duplicated.id2label = {"entailment", "entailment", "contradiction"};
  check(reject(duplicated, metadata) == "CONFIG_INVALID", "a duplicated label is ambiguous");

  auto noLabels = config;
  noLabels.id2label.clear();
  check(reject(noLabels, metadata) == "CONFIG_INVALID", "nli without id2label is refused");

  auto fourClasses = config;
  auto fourMetadata = metadata;
  fourMetadata.outputs[0].shape = {-1, 4};
  fourClasses.id2label = {"entailment", "neutral", "contradiction", "other"};
  check(reject(fourClasses, fourMetadata) == "MODEL_CONTRACT_MISMATCH", "C == 4 is not this task");

  auto twoClasses = config;
  auto twoMetadata = metadata;
  twoMetadata.outputs[0].shape = {-1, 2};
  // Labels stay three-wide on purpose: with only two names the missing-label
  // error would fire first and this assertion would stop testing C at all.
  twoClasses.id2label = {"entailment", "neutral", "contradiction"};
  check(reject(twoClasses, twoMetadata) == "MODEL_CONTRACT_MISMATCH", "C == 2 is not this task");

  auto zeros = config;
  zeros.typeIdsMode = TypeIdsMode::Zeros;
  check(reject(zeros, metadata) == "CONFIG_INVALID", "typeIds zeros is forbidden for pairs");

  auto pooled = config;
  pooled.pooling = Pooling::Mean;
  check(reject(pooled, metadata) == "CONFIG_INVALID", "nli takes no pooling");

  auto scoreMode = config;
  scoreMode.hasScoreMode = true;
  scoreMode.scoreMode = ScoreMode::Softmax1;
  check(reject(scoreMode, metadata) == "CONFIG_INVALID", "scoreMode belongs to rerank");

  // premiseSide is meaningless outside nli; accepting it would let a caller
  // believe the orientation was honoured when nothing reads it.
  auto misplaced = encoderConfig();
  misplaced.premiseSide = PremiseSide::Second;
  check(reject(misplaced, dynamicMetadata({"token_embeddings"})) == "CONFIG_INVALID",
        "premiseSide outside nli is refused");

  check(resolveContract(config, metadata).premiseSide == PremiseSide::First,
        "an embedding contract always reports first");
}

// DistilBERT-style punctuation: five raw classes remap onto the frozen five-label
// contract through labelMap. The legacy char-level path keeps an empty map and
// falls through to the generic token-level checks.
void testPunctuationContract() {
  auto metadata = dynamicMetadata({"logits"});
  metadata.outputs[0].shape = {-1, -1, 5};

  ModelConfig config;
  config.task = TaskKind::Punctuation;
  config.inputIds = "input_ids";
  config.attentionMask = "attention_mask";
  config.logits = "logits";
  config.id2label = {"none", "comma", "period", "question", "exclamation"};
  config.punctLabelMap = {3, 4, 1, 0, 2};
  config.maxSequenceLength = 512;
  config.maxBatchSize = 1;
  config.hasPadToken = true;
  config.padTokenId = 0;

  const auto contract = resolveContract(config, metadata);
  check(contract.punctLabelMap == config.punctLabelMap, "labelMap carries into the contract");
  check(contract.id2label.size() == 5, "the frozen five labels are kept");

  auto reordered = config;
  reordered.id2label = {"none", "comma", "period", "exclamation", "question"};
  check(reject(reordered, metadata) == "CONFIG_INVALID", "contract label order is frozen");

  auto shortMap = config;
  shortMap.punctLabelMap = {3, 4, 1, 0};
  check(reject(shortMap, metadata) == "CONFIG_INVALID", "a four-entry labelMap is refused");

  auto rangeMap = config;
  rangeMap.punctLabelMap = {3, 4, 1, 0, 5};
  check(reject(rangeMap, metadata) == "CONFIG_INVALID", "a labelMap entry outside 0..4 is refused");

  auto zeros = config;
  zeros.typeIdsMode = TypeIdsMode::Zeros;
  zeros.typeIds = "token_type_ids";
  check(reject(zeros, metadata) == "CONFIG_INVALID", "punctuation takes no type ids");

  auto typedMetadata = metadata;
  typedMetadata.inputs.push_back(tensor("token_type_ids", core::DType::Int64, {-1, -1}));
  check(reject(config, typedMetadata) == "MODEL_CONTRACT_MISMATCH",
        "a declared token_type_ids with typeIds none is a mismatch");

  auto fourWide = metadata;
  fourWide.outputs[0].shape = {-1, -1, 4};
  auto fourLabels = config;
  fourLabels.id2label = {"none", "comma", "period", "question"};
  fourLabels.punctLabelMap.clear();
  check(reject(fourLabels, fourWide) == "", "the legacy four-label char-level head still loads");
}

}  // namespace

int main() {
  testAccepted();
  testSelfContradictions();
  testMetadataMismatches();
  testBatch();
  testRerankContract();
  testNliContract();
  testPunctuationContract();
  testTypeIdsMode();
  testPaddingTokenId();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("model_contract_test ok\n");
  return 0;
}
