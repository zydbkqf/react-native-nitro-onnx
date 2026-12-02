#include "nitro_onnx/integration/native_run_on_image.hpp"

#include <cstddef>
#include <exception>
#include <string>
#include <variant>
#include <vector>

#include "nitro_onnx/integration/image_input.hpp"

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

NativeResult<std::vector<Tensor>> runOnImageImpl(const vision::NativePipeline& pipeline,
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

  const vision::ImageOutputSpec& output = pipeline.output();
  if (input.dtype != core::DType::Float32 || output.dtype != core::DType::Float32) {
    return NativeError{Error::Code::UnsupportedType,
                       "the fused path writes Float32; input \"" + input.name + "\" is " +
                           core::toString(input.dtype)};
  }

  // Shape compatibility before the expensive part, through the same check the
  // JS and the C++ stageImage paths use: the plan knows what it produces without
  // touching a pixel, so a mismatch costs no preprocess pass and reads the same
  // whichever entrance the caller came through.
  const InputCheck check = checkImageInput(output.shape, output.dtype, input);
  if (!check.ok()) {
    return NativeError{Error::Code::InvalidArgument,
                       describe(check, output.shape, output.dtype, input)};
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

  return session.run(names, std::vector<core::TensorView>{view}, options.outputNames);
}

}  // namespace

NativeResult<std::vector<Tensor>> runOnImage(const vision::NativePipeline& pipeline,
                                             const vision::NativeImage& image,
                                             vision::TensorBuffer& scratch,
                                             const session::NativeSession& session,
                                             const NativeRunOnImageOptions& options) {
  // Same reason as CoreBackedSession::run: the containers this function builds
  // can fail to allocate, and the promised NativeResult must still be the way
  // out. The session's own run() already converts its exceptions.
  try {
    return runOnImageImpl(pipeline, image, scratch, session, options);
  } catch (const core::Error& error) {
    return NativeError{error.code(), error.what()};
  } catch (const std::exception& error) {
    return NativeError{Error::Code::InternalError, error.what()};
  }
}

}  // namespace nitro_onnx::integration
