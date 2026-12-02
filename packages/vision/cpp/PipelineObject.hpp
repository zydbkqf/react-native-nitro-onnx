#pragma once

#include <memory>
#include <mutex>
#include <optional>

#include "HybridImagePipelineSpec.hpp"
#include "ImageSpec.hpp"
#include "PipelineConfig.hpp"

#include "nitro_onnx/vision/native_access.hpp"
#include "nitro_onnx/vision/preprocess.hpp"

namespace margelo::nitro::onnx::vision {

class ImageObject;

// `ImagePipeline`: one compiled plan, applied to frame after frame.
//
// The plan is copied, not shared through a pointer, because PreprocessPlan is
// already a handle over a const Impl: copying is a refcount bump, and a copy
// captured by a worker lambda keeps working even if `initialize` replaces the
// plan meanwhile.
class PipelineObject final : public HybridImagePipelineSpec {
 public:
  PipelineObject();

  std::shared_ptr<Promise<void>> initialize(const PipelineConfig& config) override;
  bool isInitialized() override;
  TensorSpec getOutput() override;
  std::shared_ptr<Promise<ImageTensor>> process(
      const std::shared_ptr<HybridImageSpec>& image) override;
  std::shared_ptr<Promise<void>> processInto(const std::shared_ptr<HybridImageSpec>& image,
                                             const std::shared_ptr<ArrayBuffer>& dst) override;

  // Native face, for a package that wants to preprocess without a JS round trip.
  std::shared_ptr<nitro_onnx::vision::NativePipeline> nativePipeline() const;

 private:
  // Compiles now if the caller declared its input, otherwise on the first frame.
  void compile(const nitro_onnx::vision::ImageView& source);

  // Shared by both entry points: rejects a frame the plan cannot accept before
  // any work starts, and returns the view to hand to the worker.
  nitro_onnx::vision::ImageView checkedView(const std::shared_ptr<ImageObject>& image);

  mutable std::mutex mutex_;
  bool initialized_ = false;
  std::optional<ImageSpec> declaredInput_;
  nitro_onnx::vision::PreprocessOptions options_;
  nitro_onnx::vision::PreprocessPlan plan_;
  // What the current plan was compiled for, so a frame that changes the source
  // spec recompiles instead of producing wrong geometry silently.
  bool sourceKnown_ = false;
  std::int32_t sourceWidth_ = 0;
  std::int32_t sourceHeight_ = 0;
  nitro_onnx::vision::PixelFormat sourceFormat_ = nitro_onnx::vision::PixelFormat::Unknown;
  std::shared_ptr<nitro_onnx::vision::NativePipeline> native_;
};

}  // namespace margelo::nitro::onnx::vision
