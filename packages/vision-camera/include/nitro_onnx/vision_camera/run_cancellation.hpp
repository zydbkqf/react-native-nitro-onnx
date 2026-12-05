#pragma once

#include <atomic>
#include <cstdint>

#include "nitro_onnx/vision_camera/export.hpp"

namespace nitro_onnx::vision_camera {

// One camera's frame runs share this counter. `stop()` and `release()` bump it,
// and a JS stage that captured an older value learns that *its own* camera
// withdrew the frame. A process-wide flag would tell it that some camera
// somewhere stopped, which cancels frames a camera still wants.
class RunCancellation {
 public:
  void cancel() noexcept { generation_.fetch_add(1, std::memory_order_acq_rel); }

  std::uint64_t generation() const noexcept {
    return generation_.load(std::memory_order_acquire);
  }

 private:
  std::atomic<std::uint64_t> generation_{0};
};

// The cancellation in effect on this thread. Written by PipelineRunner around a
// frame, read by stages; nullptr outside a run, which keeps a stage usable from
// a test or a host tool that has no scheduler.
namespace detail {
// Inline so every translation unit that reads or writes it shares the same
// object inside one module; an extern definition would need matching visibility
// on both ends and would split between the library and a test copy.
NITRO_ONNX_VISION_CAMERA_API inline thread_local const RunCancellation* currentRun = nullptr;
}

// RAII binding. Restores the previous value, so a stage that runs inside another
// run (a nested pipeline in a test) cannot leave the outer one unguarded.
class RunGuard {
 public:
  explicit RunGuard(const RunCancellation* run) noexcept : previous_(detail::currentRun) {
    detail::currentRun = run;
  }
  ~RunGuard() { detail::currentRun = previous_; }

  RunGuard(const RunGuard&) = delete;
  RunGuard& operator=(const RunGuard&) = delete;

 private:
  const RunCancellation* previous_;
};

// Null when this thread is not inside a frame run.
inline const RunCancellation* currentRun() noexcept { return detail::currentRun; }

}  // namespace nitro_onnx::vision_camera
