#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "nitro_onnx/core/dtype.hpp"
#include "nitro_onnx/core/metadata.hpp"
#include "nitro_onnx/integration/export.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

// The contract between what a PreprocessPlan produces and what a model accepts.
//
// ONNX Runtime does report a shape mismatch, but only as one line after it has
// already accepted the tensors: naming the axis, the declared size and the
// produced size here turns a "got 384, expected 640" scavenger hunt into a
// message the caller can act on. Everything in this header is pure: no session,
// no ONNX Runtime, no state. checkImageInput copies the two shapes, so it is not
// noexcept: a failed allocation there is an exception, not a process abort.
namespace nitro_onnx::integration {

enum class InputIssue : std::uint8_t {
  None = 0,
  NotATensor,     // the model entry is a sequence/map/optional, not a tensor
  DType,          // the plan writes Float32, the model wants another element type
  Rank,           // produced rank differs from the declared rank
  Dimension,      // a fixed dimension differs
  Layout,         // the shapes are permutations of each other: axes, not sizes
  BatchTooSmall,  // the model declares a fixed batch > 1 the plan cannot fill
};

struct InputCheck {
  InputIssue issue = InputIssue::None;
  // Which axis disagreed, when the issue is axis-specific.
  std::size_t dimension = 0;
  std::int64_t expected = 0;
  std::int64_t actual = 0;

  bool ok() const noexcept { return issue == InputIssue::None; }
};

NITRO_ONNX_INTEGRATION_API const char* toString(InputIssue issue) noexcept;

// A declared dimension of -1 is dynamic and accepts whatever the plan produced;
// every other dimension has to agree exactly. Nothing here is allowed to
// broadcast, pad or infer a batch: the plan's shape is what the model gets.
NITRO_ONNX_INTEGRATION_API InputCheck checkImageInput(
    const std::vector<std::int64_t>& shape, core::DType dtype,
    const core::TensorInfo& modelInput);

// One readable line, e.g.
//   input 'images' declares [1,3,640,640] float32; the plan produces
//   [1,3,224,224] float32 (axis 2: 640 vs 224)
NITRO_ONNX_INTEGRATION_API std::string describe(const InputCheck& check,
                                                const std::vector<std::int64_t>& shape,
                                                core::DType dtype,
                                                const core::TensorInfo& modelInput);

// Validates the plan's output against the model input first and only then runs
// it into caller-owned dst, throwing core::Error(InvalidArgument) with
// describe()'s message when they disagree. dst is meant to be reused across
// frames: its extent and format must match the plan, exactly like
// PreprocessPlan::applyToTensor.
NITRO_ONNX_INTEGRATION_API void stageImage(const vision::PreprocessPlan& plan,
                                           const vision::ImageView& source,
                                           vision::TensorBuffer& dst,
                                           const core::TensorInfo& modelInput);

// Same, with a buffer allocated from the plan's own output description. One
// allocation per call; prefer the overload above in a frame loop.
NITRO_ONNX_INTEGRATION_API vision::TensorBuffer stageImage(const vision::PreprocessPlan& plan,
                                                           const vision::ImageView& source,
                                                           const core::TensorInfo& modelInput);

}  // namespace nitro_onnx::integration
