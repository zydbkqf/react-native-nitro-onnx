#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/session/native_session.hpp"
#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

// The native face of runOnImage: same shape of work as the JavaScript one, minus
// JavaScript.
//
// The JavaScript path pays for every hop: process() resolves through a Promise
// queue, the preprocessed frame becomes an ArrayBuffer, and session.run() copies
// it back into native memory before ONNX Runtime sees it. This function hands
// the preprocessed tensor straight from the scratch buffer to run(), so that
// staging copy does not exist.
//
// Only correctness is promised here, not zero copies overall: model outputs are
// still marshalled to JavaScript when they leave this package.
namespace nitro_onnx::integration {

struct NativeRunOnImageOptions {
  // Empty means the model's first input, exactly as the JavaScript face does.
  std::string_view inputName;
  // Empty means every model output, in metadata order.
  std::vector<std::string> outputNames;
};

// Synchronous on the calling thread: preprocess, then infer, no dispatch. `src`
// pixels are read where they lie, so a `PixelHosting::Host` image must only be
// processed on the thread that owns it; the caller decides where this runs.
//
// `scratch` must match `pipeline.output()`. It is reused across frames and its
// memory is borrowed by run() until it returns, so one scratch buffer per worker.
//
// Returns a status instead of throwing: this is the seam a Nitro binding calls,
// and a failed frame is data the caller reports, not an exception across an FFI
// boundary.
NITRO_ONNX_INTEGRATION_API core::NativeResult<std::vector<core::Tensor>> runOnImage(
    const vision::NativePipeline& pipeline, const vision::NativeImage& image,
    vision::TensorBuffer& scratch, const session::NativeSession& session,
    const NativeRunOnImageOptions& options = {});

}  // namespace nitro_onnx::integration
