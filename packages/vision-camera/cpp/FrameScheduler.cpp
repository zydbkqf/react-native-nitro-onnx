#include "nitro_onnx/vision_camera/frame_scheduler.hpp"

#include <algorithm>

namespace nitro_onnx::vision_camera {

namespace {

constexpr double kNsPerSecond = 1'000'000'000.0;

std::uint64_t clampDeadline(double requestedNs, std::uint64_t minNs, std::uint64_t maxNs) {
  if (requestedNs <= 0) return minNs;
  const double clamped = std::clamp(requestedNs, static_cast<double>(minNs),
                                     static_cast<double>(maxNs));
  return static_cast<std::uint64_t>(clamped);
}

}  // namespace

FrameScheduler::FrameScheduler(SchedulerConfig config) : config_(config) {
  if (config_.maxInFlight < 1) config_.maxInFlight = 1;
}

void FrameScheduler::start() {
  std::lock_guard<std::mutex> lock(mutex_);
  running_ = true;
  hasAdmitted_ = false;
}

void FrameScheduler::stop() {
  std::lock_guard<std::mutex> lock(mutex_);
  running_ = false;
  dropQueuedLocked();
}

void FrameScheduler::dropQueuedLocked() {
  stats_.droppedReleased += queue_.size();
  queue_.clear();
}

bool FrameScheduler::running() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return running_;
}

Admission FrameScheduler::admit(std::uint64_t nowNs) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!running_) {
    ++stats_.droppedNotRunning;
    return {false, DropReason::NotRunning};
  }
  if (config_.maxFps > 0) {
    const std::uint64_t interval = static_cast<std::uint64_t>(kNsPerSecond / config_.maxFps);
    // The first frame after start() always passes: there is nothing to throttle
    // against yet.
    if (hasAdmitted_ && nowNs - lastAdmitNs_ < interval) {
      ++stats_.droppedFps;
      return {false, DropReason::FpsLimit};
    }
    lastAdmitNs_ = nowNs;
    hasAdmitted_ = true;
  }
  ++stats_.admitted;
  return {true, DropReason::None};
}

bool FrameScheduler::submit(std::unique_ptr<vision::IFrameLease> lease,
                            vision::FrameMetadata metadata, std::uint64_t nowNs) {
  if (lease == nullptr) return false;

  std::lock_guard<std::mutex> lock(mutex_);
  if (!running_) {
    ++stats_.droppedNotRunning;
    return false;  // lease destructs here, releasing the platform buffer
  }

  const bool busy = inFlight_ >= config_.maxInFlight || !queue_.empty();
  if (busy && config_.policy == FramePolicy::None) {
    ++stats_.droppedBackpressure;
    return false;
  }

  auto frame = std::make_shared<CameraFrame>(std::move(lease), std::move(metadata),
                                             deadlineFor(nowNs));
  if (busy && !queue_.empty()) {
    // Latest: the queued frame is the one to give up, never the running task.
    // When only the in-flight slot is busy the queue is empty; there is nothing
    // to replace and the new frame waits its turn.
    ++stats_.droppedReplaced;
    queue_.pop_front();
  }
  queue_.push_back(std::move(frame));
  ++stats_.submitted;
  return true;
}

std::shared_ptr<CameraFrame> FrameScheduler::take(std::uint64_t nowNs) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (inFlight_ >= config_.maxInFlight || queue_.empty()) return nullptr;

  std::shared_ptr<CameraFrame> frame = std::move(queue_.front());
  queue_.pop_front();
  if (frame->expired(nowNs)) {
    // Do not hand out a handle that can no longer read anything.
    ++stats_.expired;
    return nullptr;
  }
  ++inFlight_;
  ++stats_.taken;
  return frame;
}

void FrameScheduler::complete() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (inFlight_ > 0) --inFlight_;
  ++stats_.completed;
}

void FrameScheduler::abandon() {
  std::lock_guard<std::mutex> lock(mutex_);
  // Not counted as completed: the frame never finished, and folding it into
  // `completed` would make a P95-style "how many frames ran" question lie.
  if (inFlight_ > 0) --inFlight_;
}

std::int32_t FrameScheduler::tick(std::uint64_t nowNs) {
  std::lock_guard<std::mutex> lock(mutex_);
  std::int32_t closed = 0;
  while (!queue_.empty() && queue_.front()->expired(nowNs)) {
    queue_.front()->close();
    queue_.pop_front();
    ++closed;
    ++stats_.expired;
  }
  return closed;
}

SchedulerStats FrameScheduler::stats() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return stats_;
}

std::int32_t FrameScheduler::inFlight() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return inFlight_;
}

std::int32_t FrameScheduler::queued() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return static_cast<std::int32_t>(queue_.size());
}

std::uint64_t FrameScheduler::deadlineFor(std::uint64_t nowNs) const {
  const double fps = config_.maxFps > 0 ? config_.maxFps : 30.0;
  const double requested = config_.deadlineFactor / fps * kNsPerSecond;
  return nowNs + clampDeadline(requested, config_.minDeadlineNs, config_.maxDeadlineNs);
}

}  // namespace nitro_onnx::vision_camera
