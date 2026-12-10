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

}  // namespace

int main() {
  testAccepted();
  testSelfContradictions();
  testMetadataMismatches();
  testBatch();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("model_contract_test ok\n");
  return 0;
}
