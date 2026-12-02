#pragma once

#include <memory>

#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/native_access.hpp"

// The types are named after their package's C++ namespace, and only forward
// declared here: a package that orchestrates vision must be able to ask for a
// native handle without pulling Nitro or JSI headers into its public ABI.
namespace margelo::nitro::onnx::vision {
class HybridImageSpec;
class HybridImagePipelineSpec;
}  // namespace margelo::nitro::onnx::vision

namespace nitro_onnx::vision {

// Bridge from the JavaScript object to the native handle, for packages that
// compose vision with something else (integration). Returns null when the
// object was not created by this package, so the caller can report a wrong
// argument instead of casting a foreign vtable.
NITRO_ONNX_VISION_API std::shared_ptr<NativeImage> nativeImage(
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImageSpec>& image);

NITRO_ONNX_VISION_API std::shared_ptr<NativePipeline> nativePipeline(
    const std::shared_ptr<margelo::nitro::onnx::vision::HybridImagePipelineSpec>& pipeline);

}  // namespace nitro_onnx::vision
