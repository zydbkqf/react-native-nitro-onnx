#include "model/Seq2SeqEngine.hpp"

#include <algorithm>
#include <utility>

#include "TextErrors.hpp"
#include "model/CoreErrorMapping.hpp"
#include "model/CheckedSize.hpp"
#include "model/Seq2SeqContract.hpp"

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;

namespace {

[[noreturn]] void runFailed(const core::NativeError& error) {
  throwCoreRunError(error);
}

[[noreturn]] void contractBroken(const std::string& detail) {
  throw TextException(TextErrorCode::ModelContractMismatch, detail);
}

const core::TensorInfo* findInput(const std::vector<core::TensorInfo>& inputs, const std::string& name) {
  for (const core::TensorInfo& info : inputs) {
    if (info.name == name) return &info;
  }
  return nullptr;
}

}  // namespace

struct Seq2SeqEngine::Impl {
  LoadedModelSession encoder;
  LoadedModelSession decoder;
  Seq2SeqLimits limits;

  // Resolved once at construction so a graph whose ids are int32 fails at load
  // time instead of on the first sentence.
  std::string encoderIdsName;
  std::string encoderMaskName;
  std::string decoderIdsName;
  std::string decoderHiddenName;

  const core::Tensor& output(const core::NativeResult<std::vector<core::Tensor>>& result,
                             const std::string& what) const {
    if (const core::NativeError* error = std::get_if<core::NativeError>(&result)) runFailed(*error);
    const auto& outputs = std::get<std::vector<core::Tensor>>(result);
    if (outputs.empty()) {
      throw TextException(TextErrorCode::InferenceFailed, what + " returned no outputs");
    }
    return outputs.front();
  }

  // The result owns the hidden states ONNX Runtime produced, so it has to stay
  // alive for as long as any view of them is borrowed.
  core::NativeResult<std::vector<core::Tensor>> runEncoder(const std::vector<std::int32_t>& sourceIds) const {
    std::vector<std::int64_t> ids(sourceIds.begin(), sourceIds.end());
    std::vector<std::int64_t> mask(sourceIds.size(), 1);
    const std::vector<std::int64_t> shape{1, static_cast<std::int64_t>(sourceIds.size())};
    const std::vector<core::TensorView> views{
        core::TensorView{ids.data(), ids.size() * sizeof(std::int64_t), shape, core::DType::Int64},
        core::TensorView{mask.data(), mask.size() * sizeof(std::int64_t), shape, core::DType::Int64},
    };
    const std::vector<std::string> names{encoderIdsName, encoderMaskName};
    return encoder.session->run(names, views, {});
  }
};

Seq2SeqEngine::Seq2SeqEngine(LoadedModelSession encoder, LoadedModelSession decoder, Seq2SeqLimits limits)
    : impl_(std::make_unique<Impl>()) {
  if (!encoder.session || !decoder.session) {
    throw TextException(TextErrorCode::ConfigInvalid, "both the encoder and the decoder graph are required");
  }
  if (limits.vocabSize == 0) {
    throw TextException(TextErrorCode::ConfigInvalid, "vocabSize must be declared by the catalog entry");
  }
  if (limits.maxNewTokens == 0) {
    throw TextException(TextErrorCode::ConfigInvalid, "maxNewTokens must be at least 1");
  }
  impl_->encoder = std::move(encoder);
  impl_->decoder = std::move(decoder);
  impl_->limits = limits;

  // Names come from the catalog-free convention both exported graphs share. A
  // graph that does not follow it is rejected here rather than fed by position:
  // feeding by position is how a mask ends up in the ids slot and the model
  // still returns a tensor.
  const std::vector<core::TensorInfo>& encoderInputs = impl_->encoder.session->inputs();
  const std::vector<core::TensorInfo>& decoderInputs = impl_->decoder.session->inputs();
  const core::TensorInfo* idsIn = findInput(encoderInputs, "input_ids");
  const core::TensorInfo* maskIn = findInput(encoderInputs, "attention_mask");
  const core::TensorInfo* decoderIdsIn = findInput(decoderInputs, "decoder_input_ids");
  const core::TensorInfo* hiddenIn = findInput(decoderInputs, "encoder_hidden_states");
  if (idsIn == nullptr || maskIn == nullptr) {
    contractBroken("the encoder graph must declare 'input_ids' and 'attention_mask'");
  }
  if (decoderIdsIn == nullptr || hiddenIn == nullptr) {
    contractBroken("the decoder graph must declare 'decoder_input_ids' and 'encoder_hidden_states'");
  }
  if (hiddenIn->dtype != core::DType::Float32) {
    contractBroken("the decoder expects '" + hiddenIn->name + "' as " + core::toString(hiddenIn->dtype) +
                   "; the encoder output is float32");
  }
  // Both graphs read token ids; an int32 export would otherwise load and only
  // fail on the first decode step.
  requireInt64Ids(*idsIn, "encoder");
  requireInt64Ids(*maskIn, "encoder");
  requireInt64Ids(*decoderIdsIn, "decoder");
  impl_->encoderIdsName = idsIn->name;
  impl_->encoderMaskName = maskIn->name;
  impl_->decoderIdsName = decoderIdsIn->name;
  impl_->decoderHiddenName = hiddenIn->name;
}

Seq2SeqEngine::~Seq2SeqEngine() = default;

Seq2SeqResult Seq2SeqEngine::run(const Seq2SeqRequest& request) const {
  const Impl& self = *impl_;
  const Seq2SeqLimits& limits = self.limits;

  if (request.sourceIds.empty()) {
    throw TextException(TextErrorCode::InvalidInput, "sourceIds must hold at least one token");
  }
  if (limits.maxSourceTokens != 0 && request.sourceIds.size() > limits.maxSourceTokens) {
    // Truncation would rewrite the first sentence and leave the rest untouched
    // while reporting success for the whole input.
    throw TextException(TextErrorCode::InputTooLong,
                        "the prompt encodes to " + std::to_string(request.sourceIds.size()) +
                            " tokens, the model caps at " + std::to_string(limits.maxSourceTokens));
  }
  if (request.cancelled && request.cancelled()) {
    throw TextException(TextErrorCode::RequestCancelled, "the decode was cancelled before the encoder ran");
  }

  const core::NativeResult<std::vector<core::Tensor>> encoderResult = self.runEncoder(request.sourceIds);
  const core::Tensor& hidden = self.output(encoderResult, "the encoder");
  const std::vector<std::int64_t>& hiddenShape = hidden.shape();
  if (hiddenShape.size() != 3 || hiddenShape[0] != 1 ||
      static_cast<std::size_t>(hiddenShape[1]) != request.sourceIds.size()) {
    contractBroken("the encoder returned shape [" + std::to_string(hiddenShape.size()) + " dims], expected [1," +
                   std::to_string(request.sourceIds.size()) + ",H]");
  }
  if (hidden.dtype() != core::DType::Float32) {
    contractBroken("the encoder returned a non-float32 hidden state");
  }
  const std::size_t hiddenSize = static_cast<std::size_t>(hiddenShape[2]);

  if (limits.memoryBudgetBytes != 0) {
    // The logits tensor is the peak: the decoder returns every position, so one
    // step allocates maxNewTokens x vocab floats. Computed before the first step
    // because throwing after half a sentence produced is the same as throwing
    // before, only slower.
    const std::size_t hiddenBytes = checkedTensorBytes("the encoder activations", request.sourceIds.size(),
                                                      hiddenSize, sizeof(float), TextErrorCode::MemoryLimitExceeded);
    const std::size_t logitsBytes = checkedTensorBytes("the decoder logits", limits.maxNewTokens, limits.vocabSize,
                                                       sizeof(float), TextErrorCode::MemoryLimitExceeded);
    const std::size_t need = checkedSum("the activation estimate", hiddenBytes, logitsBytes,
                                        TextErrorCode::MemoryLimitExceeded);
    if (need > limits.memoryBudgetBytes) {
      throw TextException(TextErrorCode::MemoryLimitExceeded,
                          "the decode needs about " + std::to_string(need) + " bytes of activations, the cap is " +
                              std::to_string(limits.memoryBudgetBytes));
    }
  }

  GreedySettings settings;
  settings.ids = limits.ids;
  settings.maxNewTokens = limits.maxNewTokens;
  settings.vocabSize = limits.vocabSize;

  const core::TensorView hiddenView{hidden.data(), hidden.byteSize(), hiddenShape, hidden.dtype()};

  std::vector<std::int64_t> fed;
  fed.reserve(limits.maxNewTokens + 1);

  const GreedyOutcome outcome = greedyDecode(settings, [&](const std::vector<std::int32_t>& prefix) {
    if (request.cancelled && request.cancelled()) {
      throw TextException(TextErrorCode::RequestCancelled, "the decode was cancelled at step " +
                                                               std::to_string(prefix.size()));
    }
    fed.assign(prefix.begin(), prefix.end());
    const std::vector<std::int64_t> shape{1, static_cast<std::int64_t>(fed.size())};
    const std::vector<core::TensorView> views{
        core::TensorView{fed.data(), fed.size() * sizeof(std::int64_t), shape, core::DType::Int64},
        hiddenView,
    };
    const std::vector<std::string> names{self.decoderIdsName, self.decoderHiddenName};
    const core::NativeResult<std::vector<core::Tensor>> decodeResult = self.decoder.session->run(names, views, {});
    const core::Tensor& logits = self.output(decodeResult, "the decoder");

    // Shape, dtype and buffer size are one check: a float16 tensor has the right
    // shape, and the pointer cast below would read it at twice the element width.
    requireFloat32Logits("the decoder logits", logits.shape(), logits.dtype(), logits.byteSize(), fed.size(),
                         limits.vocabSize);
    const std::size_t vocab = limits.vocabSize;
    const float* base = static_cast<const float*>(logits.data());
    if (base == nullptr) {
      throw TextException(TextErrorCode::InferenceFailed, "the decoder returned an empty logits buffer");
    }
    // Only the last position matters, and copying the prefix would allocate
    // maxNewTokens x vocab floats for no reason.
    const float* row = base + (fed.size() - 1) * vocab;
    return std::vector<float>(row, row + vocab);
  });

  Seq2SeqResult result;
  result.ids = outcome.ids;
  result.finish = outcome.finish;
  return result;
}

std::vector<::nitro_onnx::core::ExecutionEvidence> Seq2SeqEngine::executionEvidence() const {
  std::vector<::nitro_onnx::core::ExecutionEvidence> out;
  auto append = [&](const LoadedModelSession& loaded) {
    if (!loaded.session) return;
    loaded.session->finishProfiling();
    auto ev = loaded.session->executionEvidence();
    out.insert(out.end(), ev.begin(), ev.end());
  };
  append(impl_->encoder);
  append(impl_->decoder);
  return out;
}

}  // namespace nitro::onnx::text