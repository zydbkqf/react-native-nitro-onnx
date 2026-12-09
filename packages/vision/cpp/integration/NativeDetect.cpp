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
  if (options.tensorQuarters != 0 && options.mode != NativeDetectOptions::Mode::Yolo &&
      options.mode != NativeDetectOptions::Mode::PaddleDb) {
    return NativeError{Error::Code::UnsupportedType,
                       "tensorQuarters is only wired into the YOLO and PaddleDb decoders"};
  }
  NativeRunOnImageOptions run = options.run;
  run.tensorQuarters = options.tensorQuarters;
  auto ran = runOnImage(pipeline, image, scratch, session, run);
  if (const NativeError* error = std::get_if<NativeError>(&ran)) {
    return *error;
  }
  std::vector<Tensor>& outputs = std::get<std::vector<Tensor>>(ran);
  if (outputs.empty()) {
    return NativeError{Error::Code::UnsupportedType, "decode: the model produced no output"};
  }

  // The returned tensors follow the *requested* order, not the metadata order:
  // Session::run returns a named subset in the order the names were given. So
  // the index has to be resolved against the same list runOnImage used.
  std::size_t index = 0;
  if (!options.outputName.empty()) {
    std::vector<std::string_view> requested;
    if (!options.run.outputNames.empty()) {
      requested.reserve(options.run.outputNames.size());
      for (const std::string& name : options.run.outputNames) {
        requested.push_back(name);
      }
    } else {
      const std::vector<core::TensorInfo>& declared = session.outputs();
      requested.reserve(declared.size());
      for (const core::TensorInfo& info : declared) {
        requested.push_back(info.name);
      }
    }

    bool found = false;
    for (std::size_t i = 0; i < requested.size(); ++i) {
      if (requested[i] == options.outputName) {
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
    if (index >= outputs.size()) {
      return NativeError{Error::Code::InternalError,
                         "decode: the session returned " + std::to_string(outputs.size()) +
                             " tensors for " + std::to_string(requested.size()) + " names"};
    }
  }

  try {
    switch (options.mode) {
      case NativeDetectOptions::Mode::PaddleDb: {
        models::DbDetectionOptions db = options.dbDetection;
        db.tensorQuarters = options.tensorQuarters;
        return models::detectPaddleDb(borrow(outputs.at(index)), pipeline.geometry(), db);
      }
      case NativeDetectOptions::Mode::DocumentQuad: {
        const auto quad = models::detectDocumentQuad(borrow(outputs.at(index)),
                                                     pipeline.geometry(), options.documentQuad);
        if (!quad.has_value()) {
          return std::vector<models::Detection>{};
        }
        return std::vector<models::Detection>{*quad};
      }
      case NativeDetectOptions::Mode::DocumentMask: {
        const auto quad = models::detectDocumentMask(borrow(outputs.at(index)),
                                                     pipeline.geometry(), options.documentMask);
        if (!quad.has_value()) {
          return std::vector<models::Detection>{};
        }
        return std::vector<models::Detection>{*quad};
      }
      case NativeDetectOptions::Mode::BlazeFace: {
        if (outputs.size() < 2) {
          return NativeError{Error::Code::InvalidArgument,
                             "decode: BlazeFace needs regressor and classificator outputs"};
        }
        return models::detectBlazeFace(borrow(outputs.at(0)), borrow(outputs.at(1)),
                                       pipeline.geometry(), options.blazeface);
      }
      case NativeDetectOptions::Mode::MoveNet:
        return models::detectMoveNet(borrow(outputs.at(index)), pipeline.geometry(),
                                     options.movenet);
      case NativeDetectOptions::Mode::Yolo: {
        models::DetectionOptions detection = options.detection;
        detection.tensorQuarters = options.tensorQuarters;
        return models::detectYolo(borrow(outputs.at(index)), pipeline.geometry(), detection);
      }
    }
  } catch (const models::Error& error) {
    return NativeError{toCoreCode(error.code()), error.what()};
  } catch (const std::exception& error) {
    return NativeError{Error::Code::InternalError, error.what()};
  }
}

}  // namespace

NativeResult<std::vector<models::Segmentation>> runOnImageSegment(
    const vision::NativePipeline& pipeline, const vision::NativeImage& image,
    vision::TensorBuffer& scratch, const session::NativeSession& session,
    const NativeSegmentOptions& options) {
  try {
    auto ran = runOnImage(pipeline, image, scratch, session, options.run);
    if (const NativeError* error = std::get_if<NativeError>(&ran)) {
      return *error;
    }
    std::vector<Tensor>& outputs = std::get<std::vector<Tensor>>(ran);
    if (outputs.size() < 2) {
      return NativeError{Error::Code::InvalidArgument,
                         "segment: predictions and prototypes were not both requested"};
    }
    return models::segmentYolo(borrow(outputs.at(0)), borrow(outputs.at(1)), pipeline.geometry(),
                               options.segmentation);
  } catch (const models::Error& error) {
    return NativeError{toCoreCode(error.code()), error.what()};
  } catch (const std::exception& error) {
    return NativeError{Error::Code::InternalError, error.what()};
  }
}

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
