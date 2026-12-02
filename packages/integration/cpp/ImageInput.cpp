#include "nitro_onnx/integration/image_input.hpp"

#include <algorithm>
#include <string>

#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::integration {

namespace {

std::string formatShape(const std::vector<std::int64_t>& shape) {
  std::string result = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      result += ",";
    }
    result += std::to_string(shape[i]);
  }
  return result + "]";
}

bool isPermutationOf(const std::vector<std::int64_t>& a, const std::vector<std::int64_t>& b) {
  if (a.size() != b.size() || a.size() < 2) {
    return false;
  }
  std::vector<std::int64_t> left = a;
  std::vector<std::int64_t> right = b;
  std::sort(left.begin(), left.end());
  std::sort(right.begin(), right.end());
  return left == right && a != b;
}

void requireCompiled(const vision::PreprocessPlan& plan) {
  if (!plan.valid()) {
    throw vision::Error(vision::Error::Code::InvalidArgument,
                        "PreprocessPlan is not compiled; call PreprocessPlan::compile first");
  }
}

// The one check both stageImage overloads and the native path share: a plan
// whose output the model cannot take is rejected before a buffer is allocated or
// a pixel is resampled.
void requireAcceptedByModel(const vision::ImageOutputSpec& output,
                            const core::TensorInfo& modelInput) {
  const InputCheck check = checkImageInput(output.shape, output.dtype, modelInput);
  if (!check.ok()) {
    throw core::Error(core::Error::Code::InvalidArgument,
                      describe(check, output.shape, output.dtype, modelInput));
  }
}

}  // namespace

const char* toString(InputIssue issue) noexcept {
  switch (issue) {
    case InputIssue::None:
      return "none";
    case InputIssue::NotATensor:
      return "not a tensor";
    case InputIssue::DType:
      return "element type";
    case InputIssue::Rank:
      return "rank";
    case InputIssue::Dimension:
      return "dimension";
    case InputIssue::Layout:
      return "layout";
    case InputIssue::BatchTooSmall:
      return "batch";
  }
  return "unknown";
}

InputCheck checkImageInput(const std::vector<std::int64_t>& shape, core::DType dtype,
                           const core::TensorInfo& modelInput) {
  if (!modelInput.isTensor) {
    return {InputIssue::NotATensor, 0, 0, 0};
  }
  if (modelInput.dtype != dtype) {
    return {InputIssue::DType, 0, 0, 0};
  }
  if (modelInput.shape.size() != shape.size()) {
    return {InputIssue::Rank, 0, static_cast<std::int64_t>(modelInput.shape.size()),
            static_cast<std::int64_t>(shape.size())};
  }

  for (std::size_t axis = 0; axis < shape.size(); ++axis) {
    const std::int64_t declared = modelInput.shape[axis];
    // -1 is the only dynamic marker; anything else is a promise to the runtime.
    if (declared < 0) {
      continue;
    }
    const std::int64_t produced = shape[axis];
    if (axis == 0 && declared > produced) {
      // A fixed batch larger than one cannot be filled from a single image, and
      // ONNX Runtime would reject it with a less specific message.
      return {InputIssue::BatchTooSmall, 0, declared, produced};
    }
    if (declared != produced) {
      // NCHW against NHWC is the classic mistake, and "axis 1: 640 vs 3" hides
      // it: the sizes are all correct, the order is not. Say so.
      if (isPermutationOf(shape, modelInput.shape)) {
        return {InputIssue::Layout, axis, declared, produced};
      }
      return {InputIssue::Dimension, axis, declared, produced};
    }
  }
  return {};
}

std::string describe(const InputCheck& check, const std::vector<std::int64_t>& shape,
                     core::DType dtype, const core::TensorInfo& modelInput) {
  std::string message = "input '" + modelInput.name + "' declares " + formatShape(modelInput.shape) +
                        " " + core::toString(modelInput.dtype) + "; the plan produces " +
                        formatShape(shape) + " " + core::toString(dtype);
  switch (check.issue) {
    case InputIssue::None:
      return message;
    case InputIssue::NotATensor:
      return message + ", but the model entry is a " + modelInput.typeName + ", not a tensor";
    case InputIssue::DType:
    case InputIssue::Rank:
      return message + " (" + toString(check.issue) + " differs)";
    case InputIssue::Dimension:
      return message + " (axis " + std::to_string(check.dimension) + ": " +
             std::to_string(check.expected) + " vs " + std::to_string(check.actual) + ")";
    case InputIssue::Layout:
      return message + " (the shapes are permutations of each other, so the layouts disagree, "
             "not the sizes: axis " + std::to_string(check.dimension) + " has " +
             std::to_string(check.expected) + " vs " + std::to_string(check.actual) + ")";
    case InputIssue::BatchTooSmall:
      return message + " (batch: the model needs " + std::to_string(check.expected) +
             ", one image provides " + std::to_string(check.actual) + ")";
  }
  return message;
}

void stageImage(const vision::PreprocessPlan& plan, const vision::ImageView& source,
                vision::TensorBuffer& dst, const core::TensorInfo& modelInput) {
  requireCompiled(plan);
  requireAcceptedByModel(plan.output(), modelInput);
  plan.applyToTensor(source, dst);
}

vision::TensorBuffer stageImage(const vision::PreprocessPlan& plan,
                                const vision::ImageView& source,
                                const core::TensorInfo& modelInput) {
  requireCompiled(plan);
  // Check before allocating: a 4K plan against a 224 model used to allocate a
  // full tensor only for the next call to reject it.
  const vision::ImageOutputSpec& output = plan.output();
  requireAcceptedByModel(output, modelInput);
  vision::TensorBuffer dst = vision::TensorBuffer::alloc(output.shape, output.dtype);
  plan.applyToTensor(source, dst);
  return dst;
}

}  // namespace nitro_onnx::integration
