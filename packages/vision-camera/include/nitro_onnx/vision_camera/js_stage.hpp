#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "nitro_onnx/vision/pipeline_stage.hpp"
#include "nitro_onnx/vision_camera/export.hpp"

namespace margelo::nitro {
class AnyMap;
}

namespace nitro_onnx::vision_camera {

// The `done` half of a JS stage function. Nitro converts it into a JS host
// function on the JS thread at call time, so per-frame results never cross a
// thread boundary as a reference to native state.
using JsStageDone = std::function<void(const std::shared_ptr<margelo::nitro::AnyMap>&)>;

// A JS function shaped as `(context, done) => void`. It is `void`-returning
// because that is the only signature Nitro wraps into an async callback that
// may be invoked from the pipeline thread; a function with a return value is
// bound to the JS thread and must not be called from here.
using JsStageFunction =
    std::function<void(const std::shared_ptr<margelo::nitro::AnyMap>&, const JsStageDone&)>;

// JS stage handles start above any pointer a native handle can hold, and stay
// inside 2^53 so a JS number represents them exactly.
inline constexpr std::uint64_t kJsStageHandleBase = 1ULL << 52;

// Registers the function as an installable stage. `timeoutMs` bounds one
// frame's wait for `done`; 0 keeps the native default.
NITRO_ONNX_VISION_CAMERA_API std::uint64_t registerJsStage(JsStageFunction fn, double timeoutMs);

// Removes the handle from the registry. An already assembled pipeline holds its
// own reference, so it keeps running; the handle stops resolving for new ones.
NITRO_ONNX_VISION_CAMERA_API void releaseJsStage(std::uint64_t handle);

// Null for an unknown handle or one that is not in the JS range.
NITRO_ONNX_VISION_CAMERA_API std::shared_ptr<vision::IPipelineStage> resolveJsStage(
    std::uint64_t handle);

NITRO_ONNX_VISION_CAMERA_API std::size_t liveJsStageCount();

// Wakes every frame currently waiting for its JS function. `stop()` and
// `release()` must not spend the timeout waiting for a function whose result
// nobody will read; a run that starts after this bump waits normally.
NITRO_ONNX_VISION_CAMERA_API void cancelPendingJsStages();

}  // namespace nitro_onnx::vision_camera
