#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>

#include "nitro_onnx/vision_camera/camera_frame.hpp"
#include "nitro_onnx/vision_camera/export.hpp"
#include "nitro_onnx/vision_camera/frame_policy.hpp"

namespace nitro_onnx::vision_camera {

// Decides which frames reach the processor. It never touches pixels and never
// blocks on the producer: admit() runs before the adapter retains anything,
// submit() takes ownership of an already-built lease.
//
// All timestamps are monotonic nanoseconds supplied by the caller, so the
// scheduler has no clock of its own and stays testable.
class NITRO_ONNX_VISION_CAMERA_API FrameScheduler {
public:
  explicit FrameScheduler(SchedulerConfig config);

  void start();
  // Synchronous native state only: stops admitting, empties the queue and
  // releases its leases. It does not wait for a running task to finish and does
  // not touch any JS promise.
  void stop();

  bool running() const;

  // Cheap pre-check, called by the adapter before it retains the frame.
  Admission admit(std::uint64_t nowNs);

  // Takes ownership of the lease. Returns false when the frame is dropped, in
  // which case the lease is destroyed here and the producer is released
  // immediately.
  bool submit(std::unique_ptr<vision::IFrameLease> lease, vision::FrameMetadata metadata,
              std::uint64_t nowNs);

  // Hands the next queued frame to a processor task. Null when nothing is queued
  // or all task slots are busy.
  std::shared_ptr<CameraFrame> take(std::uint64_t nowNs);

  // A processor task finished (successfully, with an error, or cancelled).
  void complete();

  // A task gave up without finishing: its frame was closed by the abandoner, but
  // the slot it occupied still has to come back. stop() cannot do it, because a
  // frame may still be running when it is called, and neither can the deadline
  // sweep, which only ever looks at the queue. Without this the slot stays taken
  // and take() returns null forever after a restart.
  void abandon();

  // Expires handles whose deadline passed. Returns how many were closed.
  std::int32_t tick(std::uint64_t nowNs);

  SchedulerStats stats() const;
  std::int32_t inFlight() const;
  std::int32_t queued() const;

  // deadline for a frame admitted at nowNs, clamped per config.
  std::uint64_t deadlineFor(std::uint64_t nowNs) const;

private:
  void dropQueuedLocked();

  mutable std::mutex mutex_;
  SchedulerConfig config_;  // normalised once in the constructor
  SchedulerStats stats_;
  std::deque<std::shared_ptr<CameraFrame>> queue_;
  std::int32_t inFlight_ = 0;
  bool running_ = false;
  bool hasAdmitted_ = false;
  std::uint64_t lastAdmitNs_ = 0;
};

}  // namespace nitro_onnx::vision_camera
