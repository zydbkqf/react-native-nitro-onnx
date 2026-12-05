#include "HybridJsStageHost.hpp"

#include <cstdint>

namespace margelo::nitro::onnx::vision::camera {

namespace vc = nitro_onnx::vision_camera;

HybridJsStageHost::HybridJsStageHost() : HybridObject(HybridJsStageHostSpec::TAG) {}

double HybridJsStageHost::make(
    const std::function<void(const std::shared_ptr<AnyMap>& /* context */,
                             const std::function<void(const std::shared_ptr<AnyMap>& /* next */)>& /* done */)>& fn,
    std::optional<double> timeoutMs) {
  const std::uint64_t handle = vc::registerJsStage(fn, timeoutMs.value_or(0));
  return static_cast<double>(handle);
}

void HybridJsStageHost::drop(double handle) {
  if (handle <= 0) return;
  vc::releaseJsStage(static_cast<std::uint64_t>(handle));
}

double HybridJsStageHost::liveCount() {
  return static_cast<double>(vc::liveJsStageCount());
}

}  // namespace margelo::nitro::onnx::vision::camera
