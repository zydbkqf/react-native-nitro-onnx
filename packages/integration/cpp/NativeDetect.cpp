#include "nitro_onnx/integration/native_detect.hpp"

#include <cstddef>
#include <exception>
#include <string>
#include <variant>

#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::integration {

namespace {

using core::Error;
using core::NativeError;
using core::NativeResult;
using core::Tensor;
using core::TensorView;

// Models reports failure with its own taxonomy; everything it can say has a core
// equivalent, so the status crossing the binding keeps core's codes.
Error::Code toCoreCode(models::Error::Code code) {
  switch (code) {
    case models::Error::Code::InvalidArgument:
      return Error::Code::InvalidArgument;
    case models::Error::Code::UnsupportedOutput:
      // "this output cannot be decoded" is the same class of answer as "this
      // input type is unsupported": the call cannot proceed as asked.
      return Error::Code::UnsupportedType;
    case models::Error::Code::Internal:
      return Error::Code::InternalError;
  }
  return Error::Code::InternalError;
}

// `Tensor` owns the bytes; this view borrows them for the length of the decode
// call only, which is exactly the contract TensorView documents.
TensorView borrow(const Tensor& tensor) {
  TensorView view;
  view.data = tensor.data();
  view.bytes = tensor.byteSize();
  view.shape = tensor.shape();
  view.dtype = tensor.dtype();
  return view;
}

NativeResult<std::vector<models::Detection>> runOnImageDetectImpl(
    const vision::NativePipeline& pipeline, const vision::NativeImage& image,
    vision::TensorBuffer& scratch, const session::NativeSession& session,
    const NativeDetectOptions& options) {
  auto ran = runOnImage(pipeline, image, scratch, session, options.run);
  if (const NativeError* error = std::get_if<NativeError>(&ran)) {
    return *error;
  }
  std::vector<Tensor>& outputs = std::get<std::vector<Tensor>>(ran);
  if (outputs.empty()) {
    return NativeError{Error::Code::UnsupportedType, "decode: the model produced no output"};
  }

  std::size_t index = 0;
  if (!options.outputName.empty()) {
    // runOnImage already validates the name it was given, so a mismatch here
    // means the caller asked to decode an output it did not request.
    const std::vector<core::TensorInfo>& declared = session.outputs();
    bool found = false;
    for (std::size_t i = 0; i < outputs.size(); ++i) {
      if (declared.at(i).name == options.outputName) {
        index = i;
        found = true;
        break;
      }
    }
    if (!found) {
      return NativeError{Error::Code::InvalidArgument,
                         "decode: output \"" + std::string(options.outputName) +
                             "\" was not requested from the session"};
    }
  }

  try {
    return models::detectYolo(borrow(outputs.at(index)), pipeline.geometry(), options.detection);
  } catch (const models::Error& error) {
    return NativeError{toCoreCode(error.code()), error.what()};
  } catch (const std::exception& error) {
    return NativeError{Error::Code::InternalError, error.what()};
  }
}

}  // namespace

NativeResult<std::vector<models::Detection>> runOnImageDetect(
    const vision::NativePipeline& pipeline, const vision::NativeImage& image,
    vision::TensorBuffer& scratch, const session::NativeSession& session,
    const NativeDetectOptions& options) {
  // Exceptions from the vision/session layers surface through their statuses;
  // this wrapper only exists so a stray std::exception from a validated call
  // cannot escape across the binding.
  try {
    return runOnImageDetectImpl(pipeline, image, scratch, session, options);
  } catch (const std::exception& error) {
    return NativeError{Error::Code::InternalError, error.what()};
  }
}

}  // namespace nitro_onnx::integration
