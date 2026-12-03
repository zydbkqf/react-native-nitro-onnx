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
  std::shared_ptr<HybridOcrSpec> createOcr() override;
  std::shared_ptr<HybridSegmenterSpec> createSegmenter() override;
  std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> rectifyDocument(
      const std::shared_ptr<HybridImageSpec>& image, const Quad& quad,
      const std::optional<RectifyOptions>& options) override;
  std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> decodeFromFile(
      const std::string& path) override;
  std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> decodeFromBytes(
      const std::shared_ptr<ArrayBuffer>& bytes) override;
};

}  // namespace margelo::nitro::onnx::vision
