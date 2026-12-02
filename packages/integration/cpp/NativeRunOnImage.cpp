#include "nitro_onnx/integration/native_run_on_image.hpp"

#include <cstddef>
#include <exception>
#include <string>
#include <variant>
#include <vector>

namespace nitro_onnx::integration {

namespace {

using core::Error;
using core::NativeError;
using core::NativeResult;
using core::Tensor;
using core::TensorInfo;

// Vision reports failure as a status variant, core as a result variant; both
// carry the same NativeError, so folding one into the other is a get().
NativeError fromStatus(const core::NativeStatus& status) {
  return std::get<NativeError>(status);
}

}  // namespace

NativeResult<std::vector<Tensor>> runOnImage(const vision::NativePipeline& pipeline,
                                             const vision::NativeImage& image,
                                             vision::TensorBuffer& scratch,
                                             const session::NativeSession& session,
                                             const NativeRunOnImageOptions& options) {
  if (!pipeline.usable()) {
    return NativeError{Error::Code::InvalidArgument, "preprocess: plan has not been compiled"};
  }

  const std::vector<TensorInfo>& inputs = session.inputs();
  if (inputs.empty()) {
    return NativeError{Error::Code::InvalidArgument, "model declares no inputs"};
  }
  if (inputs.size() > 1) {
    return NativeError{Error::Code::InvalidArgument,
                       "model declares " + std::to_string(inputs.size()) +
                           " inputs; an image can only feed one"};
  }

  const TensorInfo& input = inputs.front();
  if (!options.inputName.empty() && options.inputName != input.name) {
    return NativeError{Error::Code::InvalidArgument,
                       "model has no input named \"" + std::string(options.inputName) + "\""};
  }
  if (!input.isTensor) {
    return NativeError{Error::Code::UnsupportedType,
                       "input \"" + input.name + "\" is a " + input.typeName + ", not a tensor"};
  }

  // Shape compatibility before the expensive part: the plan knows what it
  // produces without touching a pixel, so a mismatch costs no preprocess pass.
  const std::vector<int64_t>& produced = pipeline.output().shape;
  if (produced.size() != input.shape.size()) {
    return NativeError{Error::Code::InvalidArgument,
                       "preprocessed output has rank " + std::to_string(produced.size()) +
                           " but input \"" + input.name + "\" expects rank " +
                           std::to_string(input.shape.size())};
  }
  for (std::size_t i = 0; i < produced.size(); ++i) {
    // Only a negative dimension is dynamic; a fixed one may not disagree at all.
    if (input.shape[i] >= 0 && input.shape[i] != produced[i]) {
      return NativeError{Error::Code::InvalidArgument,
                         "preprocessed output dimension " + std::to_string(i) + " is " +
                             std::to_string(produced[i]) + " but input \"" + input.name +
                             "\" expects " + std::to_string(input.shape[i])};
    }
  }
  if (input.dtype != core::DType::Float32 || pipeline.output().dtype != core::DType::Float32) {
    return NativeError{Error::Code::UnsupportedType,
                       "the fused path writes Float32; input \"" + input.name + "\" is " +
                           core::toString(input.dtype)};
  }

  const core::NativeStatus processed = pipeline.process(image, scratch);
  if (std::holds_alternative<NativeError>(processed)) {
    return fromStatus(processed);
  }

  const core::TensorView view = core::TensorView{
      .data = scratch.data(),
      .bytes = scratch.byteSize(),
      .shape = scratch.shape(),
      .dtype = scratch.dtype(),
  };

  std::vector<std::string> names;
  names.push_back(input.name);

  try {
    return session.run(names, std::vector<core::TensorView>{view}, options.outputNames);
  } catch (const std::exception& error) {
    return NativeError{Error::Code::InternalError, error.what()};
  }
}

}  // namespace nitro_onnx::integration
