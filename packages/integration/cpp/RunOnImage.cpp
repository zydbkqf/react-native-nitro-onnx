#include "nitro_onnx/integration/run_on_image.hpp"

#include <string>
#include <vector>

#include "nitro_onnx/core/error.hpp"

namespace nitro_onnx::integration {

namespace {

const core::TensorInfo& resolveInput(const core::Session& session,
                                    const RunOnImageOptions& options) {
  const std::vector<core::TensorInfo>& inputs = session.metadata().inputs;
  if (inputs.empty()) {
    throw core::Error(core::Error::Code::InvalidArgument,
                      "model declares no inputs; runOnImage has nothing to feed");
  }
  if (inputs.size() > 1) {
    throw core::Error(core::Error::Code::InvalidArgument,
                      "model declares " + std::to_string(inputs.size()) +
                          " inputs; runOnImage drives exactly one, use Session.run for the rest");
  }
  if (options.inputName.empty()) {
    return inputs.front();
  }
  if (options.inputName != inputs.front().name) {
    throw core::Error(
        core::Error::Code::InvalidArgument,
        "input '" + std::string(options.inputName) + "' is not declared by the model; the only "
        "input is '" + inputs.front().name + "'");
  }
  return inputs.front();
}

// The staged buffer is borrowed by the tensor for the duration of run(), so this
// helper takes it by reference and the caller keeps ownership.
std::vector<core::Tensor> runStaged(vision::TensorBuffer& staged, const core::Session& session,
                                    const core::TensorInfo& input,
                                    const RunOnImageOptions& options) {
  // Tensor is move-only and run() takes a vector of them by const reference:
  // an initializer list would have to copy, so the vector is built explicitly.
  // The tensor borrows staged.data(), which stays alive in the caller.
  std::vector<core::Tensor> tensors;
  tensors.push_back(
      core::Tensor::fromData(staged.data(), staged.byteSize(), staged.shape(), staged.dtype()));
  return session.run(std::vector<std::string>{input.name}, tensors, options.outputNames);
}

}  // namespace

std::vector<core::Tensor> runOnImage(const vision::PreprocessPlan& plan,
                                    const vision::ImageView& source,
                                    vision::TensorBuffer& scratch, const core::Session& session,
                                    const RunOnImageOptions& options) {
  const core::TensorInfo& input = resolveInput(session, options);
  stageImage(plan, source, scratch, input);
  return runStaged(scratch, session, input, options);
}

std::vector<core::Tensor> runOnImage(const vision::PreprocessPlan& plan,
                                    const vision::ImageView& source, const core::Session& session,
                                    const RunOnImageOptions& options) {
  const core::TensorInfo& input = resolveInput(session, options);
  vision::TensorBuffer scratch = stageImage(plan, source, input);
  return runStaged(scratch, session, input, options);
}

}  // namespace nitro_onnx::integration
