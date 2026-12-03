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
  std::shared_ptr<HybridDetectorSpec> createDetector() override;
};

}  // namespace margelo::nitro::onnx::vision
