#pragma once

#include <memory>
#include <optional>

#include "HybridJsStageHostSpec.hpp"
#include "nitro_onnx/vision_camera/js_stage.hpp"

namespace margelo::nitro::onnx::vision::camera {

/**
 * JS-facing entry for a JS function stage. Implemented in C++ on purpose: the
 * function arrives already wrapped in a thread-safe Nitro callback, so the
 * pipeline can call it from its worker without a Kotlin/Swift hop per frame.
 */
class HybridJsStageHost final : public HybridJsStageHostSpec {
 public:
  HybridJsStageHost();

  double make(
      const std::function<void(const std::shared_ptr<AnyMap>& /* context */,
                               const std::function<void(const std::shared_ptr<AnyMap>& /* next */)>& /* done */)>& fn,
      std::optional<double> timeoutMs) override;

  void drop(double handle) override;

  double liveCount() override;
};

}  // namespace margelo::nitro::onnx::vision::camera
