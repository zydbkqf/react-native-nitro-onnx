#pragma once

#include <memory>

#include "HybridOnnxIntegrationSpec.hpp"

namespace margelo::nitro::onnx::vision {

// The module, and the whole public native surface of this package: one call that
// owns both ends of the frame.
//
// No state lives here. Every invocation builds its own scratch tensor, because
// two frames in flight must never share one destination buffer, and the session
// and pipeline are borrowed from the caller, not remembered.
class NitroOnnxIntegration final : public HybridOnnxIntegrationSpec {
 public:
  NitroOnnxIntegration() : HybridObject(TAG) {}

  std::shared_ptr<Promise<RunOnImageResult>> run(
      const std::shared_ptr<margelo::nitro::onnx::vision::HybridSessionSpec>& session,
      const std::shared_ptr<margelo::nitro::onnx::vision::HybridImagePipelineSpec>& pipeline,
      const std::shared_ptr<margelo::nitro::onnx::vision::HybridImageSpec>& image,
      const std::string& inputName, const std::vector<std::string>& outputNames) override;

  std::shared_ptr<Promise<std::vector<Detection>>> detectYolo(
      const std::shared_ptr<margelo::nitro::onnx::vision::HybridSessionSpec>& session,
      const std::shared_ptr<margelo::nitro::onnx::vision::HybridImagePipelineSpec>& pipeline,
      const std::shared_ptr<margelo::nitro::onnx::vision::HybridImageSpec>& image,
      const IntegrationDetectOptions& options) override;
};

}  // namespace margelo::nitro::onnx::vision
