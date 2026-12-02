#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/integration/image_input.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

// Image in, tensors out: the one call a camera pipeline needs.
//
// This is the only place where vision (pixels, no ONNX Runtime) and core
// (ONNX Runtime, no pixels) meet. Neither includes the other: vision must not
// see core::Session, and core must not see an ImageView. The bridge lives here,
// as one function, so the two halves can keep their dependency guards.
namespace nitro_onnx::integration {

struct RunOnImageOptions {
  // Empty means the model's first input. A name that the model does not
  // declare is an error, not a silent fallback.
  std::string_view inputName;
  // Empty means every model output, in metadata order.
  std::vector<std::string> outputNames;
};

// Synchronous, because core::Session::run is: a caller that must not block its
// own thread dispatches this to a worker, and gives each worker its own scratch
// buffer (the tensor borrows memory from it until run returns).
//
// Only single-input models are driven here. A model that wants several inputs
// cannot be fed from one image, and guessing which input the image belongs to
// is exactly the kind of mistake that shows up as a slightly wrong number
// instead of an error.
//
// Throws core::Error (validation, inference) and vision::Error (plan rejects
// the source image).
NITRO_ONNX_INTEGRATION_API std::vector<core::Tensor> runOnImage(
    const vision::PreprocessPlan& plan, const vision::ImageView& source,
    vision::TensorBuffer& scratch, const core::Session& session,
    const RunOnImageOptions& options = {});

// Same, allocating one tensor buffer per call from the plan's output
// description. Convenient for tests and one-shot inference; a frame loop should
// reuse the buffer with the overload above.
NITRO_ONNX_INTEGRATION_API std::vector<core::Tensor> runOnImage(
    const vision::PreprocessPlan& plan, const vision::ImageView& source,
    const core::Session& session, const RunOnImageOptions& options = {});

}  // namespace nitro_onnx::integration
