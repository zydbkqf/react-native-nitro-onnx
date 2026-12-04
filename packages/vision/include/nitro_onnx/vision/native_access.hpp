#pragma once

#include <cstdint>
#include <memory>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/preprocess.hpp"
#include "nitro_onnx/vision/tensor_buffer.hpp"

namespace nitro_onnx::vision {

// Who keeps the pixels alive, and therefore which thread may read them.
//
// Both cases are lifetime-safe: an adopted buffer carries the owner through
// `shared_ptr<void>`, so nothing dangles. The difference is thread affinity. A
// JavaScript `ArrayBuffer` is only readable from the JS thread, so an
// orchestrator that wants to preprocess on a worker must copy first. Saying so
// here is cheaper than discovering it as a corruption report.
enum class PixelHosting : std::uint8_t { Native, Host };

// Opaque handle over a stable set of pixels. Redefines no geometry: `view()`
// hands back the same `ImageView` the plan already consumes.
class NITRO_ONNX_VISION_API NativeImage {
 public:
  virtual ~NativeImage() = default;

  virtual const ImageView& view() const = 0;
  virtual PixelHosting hosting() const = 0;
};

// Owning constructor: the buffer's planes stay alive for as long as any handle
// references them. This is the path for decoded frames.
NITRO_ONNX_VISION_API std::shared_ptr<NativeImage> nativeImage(std::shared_ptr<const ImageBuffer> buffer,
                                         PixelHosting hosting = PixelHosting::Native);

// Borrowed-but-retained constructor: for pixels this package did not allocate
// (a JavaScript ArrayBuffer, a CVPixelBuffer, an AHardwareBuffer). The owner is
// kept through the same `shared_ptr<void>` an adopted ImageBuffer uses.
NITRO_ONNX_VISION_API std::shared_ptr<NativeImage> nativeImage(const ImageView& view, std::shared_ptr<void> owner,
                                         PixelHosting hosting);

// Opaque handle over a compiled plan. `PreprocessPlan` is copyable and stateless
// after compile, so the handle can be shared by every worker.
class NITRO_ONNX_VISION_API NativePipeline {
 public:
  virtual ~NativePipeline() = default;

  // True once the plan has been compiled. A handle over an uncompiled plan
  // exists so callers can build the graph first and report later; every call
  // fails with InvalidArgument until then.
  virtual bool usable() const = 0;

  virtual const ImageOutputSpec& output() const = 0;

  // The plan's source-to-model mapping, which a caller needs to put model-space
  // results back into source pixels. Exposed here rather than left inside the
  // plan because a caller that only holds a handle would otherwise have to keep
  // a second, separately-compiled copy of the plan just to ask its geometry.
  virtual const ImageGeometry& geometry() const = 0;

  // Synchronous, on the calling thread, one pass, into caller-owned `dst`.
  // `dst` must match `output()`; a mismatch is InvalidArgument, never a partial
  // write. Reads `src` where it lies, no intermediate copy.
  virtual core::NativeStatus process(const NativeImage& src, TensorBuffer& dst) const = 0;
};

NITRO_ONNX_VISION_API std::shared_ptr<NativePipeline> nativePipeline(PreprocessPlan plan);

// Version of the native contract this package was compiled against. Compare
// before trusting a handle built elsewhere.
NITRO_ONNX_VISION_API const char* nativeApiVersion() noexcept;

}  // namespace nitro_onnx::vision
