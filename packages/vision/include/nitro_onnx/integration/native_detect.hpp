#pragma once

#include <string_view>
#include <vector>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/integration/native_run_on_image.hpp"
#include "nitro_onnx/models/db_detection.hpp"
#include "nitro_onnx/models/detection.hpp"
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

  // Which output carries the detections. Empty means the first output, which is
  // what single-head YOLO exports produce.
  std::string_view outputName;

  // False decodes a YOLO tensor; true decodes a DB probability map and returns
  // a quad on every detection.
  bool paddleDb = false;

  models::DetectionOptions detection;
  models::DbDetectionOptions dbDetection;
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

}  // namespace nitro_onnx::integration
