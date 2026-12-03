#pragma once

#include <memory>

#include "HybridOnnxVisionSpec.hpp"

namespace margelo::nitro::onnx::vision {

// The module: factories only, no state. Everything that has state lives in the
// objects it returns, so the module itself can be a singleton.
class NitroOnnxVision final : public HybridOnnxVisionSpec {
 public:
  NitroOnnxVision() : HybridObject(TAG) {}

  std::string getVersion() override;
  std::shared_ptr<HybridImageCodecSpec> createImageCodec() override;
  std::shared_ptr<HybridImagePipelineSpec> createImagePipeline() override;
  std::shared_ptr<HybridImageSpec> createImage(const ImageSpec& spec,
                                               const std::shared_ptr<ArrayBuffer>& pixels) override;
};

}  // namespace margelo::nitro::onnx::vision
