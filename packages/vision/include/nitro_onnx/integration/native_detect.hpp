#pragma once

#include <string_view>
#include <vector>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/integration/native_run_on_image.hpp"
#include "nitro_onnx/models/blazeface.hpp"
#include "nitro_onnx/models/db_detection.hpp"
#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/models/document.hpp"
#include "nitro_onnx/models/movenet.hpp"
#include "nitro_onnx/models/segmentation.hpp"
#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

// The one place where pixels, ONNX Runtime and the model task layer meet.
//
// `runOnImage` already covers "preprocess then infer". This function only adds
// what the model layer cannot do on its own: it borrows the output tensor as a
// `TensorView` and hands the pipeline's geometry to `detectYolo`, so boxes come
// back in source pixels rather than in model pixels.
//
// It lives in integration rather than in models because it is the only package
// that may see both halves: models stays ORT-free (it takes a `TensorView`, not
// a `core::Tensor`), and integration already depends on vision and session.
namespace nitro_onnx::integration {

struct NativeDetectOptions {
  // Input selection and extra outputs behave exactly as in runOnImage.
  NativeRunOnImageOptions run;

  enum class Mode {
    Yolo,
    PaddleDb,
    DocumentQuad,
    DocumentMask,
    BlazeFace,
    MoveNet,
  };
  Mode mode = Mode::Yolo;

  // Which output carries the detections. Empty means the first output, which is
  // what single-head YOLO exports produce. BlazeFace uses [0] regressors and [1]
  // classificators, so both names must be requested in `run.outputNames`.
  std::string_view outputName;

  // Quarter turns clockwise applied to the tensor before inference, undone on
  // the boxes coming out. Only YOLO decodes with a rotation contract today; any
  // other mode rejects a non-zero value instead of ignoring it.
  std::int32_t tensorQuarters = 0;

  models::DetectionOptions detection;
  models::DbDetectionOptions dbDetection;
  models::DocumentQuadOptions documentQuad;
  models::DocumentMaskOptions documentMask;
  models::BlazeFaceOptions blazeface;
  models::MoveNetOptions movenet;
};

// Same threading and buffer rules as `runOnImage`: synchronous on the calling
// thread, and `scratch` is reused across frames with its memory borrowed until
// this returns.
//
// A model-layer rejection (wrong rank, a layout it cannot tell apart, a bad
// class id) comes back as a status, not as an exception: this is a binding seam
// too.
NITRO_ONNX_INTEGRATION_API core::NativeResult<std::vector<models::Detection>> runOnImageDetect(
    const vision::NativePipeline& pipeline, const vision::NativeImage& image,
    vision::TensorBuffer& scratch, const session::NativeSession& session,
    const NativeDetectOptions& options = {});

struct NativeSegmentOptions {
  NativeRunOnImageOptions run;
  models::SegmentationOptions segmentation;
};

// YOLOv8-seg path: `run.outputNames` must name the prediction head and prototype
// head in that order. Masks come back cropped to each instance box, in source
// pixels.
NITRO_ONNX_INTEGRATION_API core::NativeResult<std::vector<models::Segmentation>> runOnImageSegment(
    const vision::NativePipeline& pipeline, const vision::NativeImage& image,
    vision::TensorBuffer& scratch, const session::NativeSession& session,
    const NativeSegmentOptions& options = {});

}  // namespace nitro_onnx::integration
