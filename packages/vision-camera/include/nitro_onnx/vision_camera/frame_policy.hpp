#pragma once

#include <cstdint>

namespace nitro_onnx::vision_camera {

// How a busy scheduler treats a frame that arrives while the previous one is
// still processing.
//   Latest — keep the newest frame, replace whatever is still queued.
//   None   — refuse the new frame, keep the one already in flight.
enum class FramePolicy {
  Latest,
  None,
};

// Why a frame never reached the processor. Anything other than None also means
// the adapter must drop its lease immediately: it was dropped before the pixels
// were retained, which is the cheap place to drop.
enum class DropReason {
  None,
  NotRunning,
  FpsLimit,
  Backpressure,
  Replaced,
  Released,
};

struct SchedulerConfig {
  FramePolicy policy = FramePolicy::Latest;

  // Frames per second cap. Zero or negative disables the cap. The check runs
  // before the adapter retains anything, so a throttled frame costs no lease.
  double maxFps = 30.0;

  // How many processor tasks may run at once. One is the useful default: the
  // pipeline is the bottleneck, extra tasks only hold more platform buffers.
  std::int32_t maxInFlight = 1;

  // deadline = deadlineFactor / maxFps seconds, clamped to the two bounds below.
  // 4 frames at 30fps is 133ms; the floor keeps a high-fps config from expiring
  // a frame before any inference could finish.
  double deadlineFactor = 4.0;
  std::uint64_t minDeadlineNs = 33'000'000ull;
  std::uint64_t maxDeadlineNs = 1'000'000'000ull;
};

struct Admission {
  bool accepted = false;
  DropReason reason = DropReason::NotRunning;
};

struct SchedulerStats {
  // Accepted by the rate limiter and handed to the adapter.
  std::uint64_t admitted = 0;
  // Refused before any lease existed.
  std::uint64_t droppedNotRunning = 0;
  std::uint64_t droppedFps = 0;
  std::uint64_t droppedBackpressure = 0;
  // Accepted earlier, then replaced in the queue by a newer frame.
  std::uint64_t droppedReplaced = 0;
  // Still queued when stop() ran; its lease was released, not processed.
  std::uint64_t droppedReleased = 0;
  std::uint64_t submitted = 0;
  std::uint64_t taken = 0;
  // Handles that hit their deadline before being taken or finished.
  std::uint64_t expired = 0;
  std::uint64_t completed = 0;
};

}  // namespace nitro_onnx::vision_camera
