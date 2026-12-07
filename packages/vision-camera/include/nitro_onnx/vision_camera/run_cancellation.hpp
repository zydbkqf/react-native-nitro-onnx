#pragma once

#include <atomic>
#include <cstdint>

#include "nitro_onnx/vision_camera/export.hpp"

namespace nitro_onnx::vision_camera {

// One camera's frame runs share this counter. `stop()` and `release()` bump it,
// and a frame that captured an older value learns that *its own* camera withdrew
// the run. A process-wide flag would tell it that some camera somewhere stopped,
// which cancels frames a camera still wants.
class RunCancellation {
 public:
  void cancel() noexcept { generation_.fetch_add(1, std::memory_order_acq_rel); }

  std::uint64_t generation() const noexcept {
    return generation_.load(std::memory_order_acquire);
  }

 private:
  std::atomic<std::uint64_t> generation_{0};
};

// The cancellation and its generation as seen by this thread's frame. Written by
// RunGuard once per frame, read by stages. The generation is frozen at frame
// start: a stop() that lands while a native stage runs must also cancel the JS
// stage that comes after it, so a stage may not re-read the live counter.
// Empty binding (null run) keeps a stage usable from a test or a host tool with
// no scheduler.
namespace detail {
struct RunScope {
  const RunCancellation* run = nullptr;
  std::uint64_t generation = 0;
};

// Inline so every translation unit that reads or writes it shares the same
// object inside one module; an extern definition would need matching visibility
// on both ends and would split between the library and a test copy.
NITRO_ONNX_VISION_CAMERA_API inline thread_local RunScope currentRun;
}

// RAII binding. Captures the generation at construction and restores the
// previous scope on destruction, so a stage that runs inside another run (a
// nested pipeline in a test) cannot leave the outer one unguarded.
class RunGuard {
 public:
  explicit RunGuard(const RunCancellation* run) noexcept : RunGuard(run, captureGeneration(run)) {}

  // For a caller that already read the counter: a frame is taken from the
  // scheduler before the run begins, and a stop() landing in that window would
  // otherwise be invisible — the frame would capture the post-stop value and
  // keep running on a camera that already withdrew it.
  RunGuard(const RunCancellation* run, std::uint64_t generation) noexcept
      : previous_(detail::currentRun),
        generation_(run != nullptr ? generation : 0) {
    detail::currentRun = {run, generation_};
  }
  ~RunGuard() { detail::currentRun = previous_; }

  RunGuard(const RunGuard&) = delete;
  RunGuard& operator=(const RunGuard&) = delete;

  // Generation this frame started with; compare against the live counter.
  std::uint64_t generation() const noexcept { return generation_; }

  /** Reads the counter, or 0 when there is none. Call before taking a frame. */
  static std::uint64_t captureGeneration(const RunCancellation* run) noexcept {
    return run != nullptr ? run->generation() : 0;
  }

 private:
  detail::RunScope previous_;
  std::uint64_t generation_;
};

// Null when this thread is not inside a frame run.
inline const RunCancellation* currentRun() noexcept { return detail::currentRun.run; }

// Generation captured when this thread's frame run started; 0 outside a run.
inline std::uint64_t currentRunGeneration() noexcept {
  return detail::currentRun.generation;
}

}  // namespace nitro_onnx::vision_camera
