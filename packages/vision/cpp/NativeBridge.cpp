#include "nitro_onnx/vision/native_bridge.hpp"

#include "ImageObject.hpp"
#include "PipelineObject.hpp"

namespace nitro_onnx::vision {

std::shared_ptr<NativeImage> nativeImage(
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImageSpec>& image) {
  // The cast is done here, where the concrete type is the canonical one: an
  // image from another package has a different dynamic type and must not be
  // treated as ours.
  const auto object = std::dynamic_pointer_cast<margelo::nitro::onnx::vision::ImageObject>(image);
  return object == nullptr ? nullptr : object->nativeImage();
}

std::shared_ptr<NativePipeline> nativePipeline(
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImagePipelineSpec>& pipeline) {
  const auto object =
      std::dynamic_pointer_cast<margelo::nitro::onnx::vision::PipelineObject>(pipeline);
  return object == nullptr ? nullptr : object->nativePipeline();
}

}  // namespace nitro_onnx::vision
