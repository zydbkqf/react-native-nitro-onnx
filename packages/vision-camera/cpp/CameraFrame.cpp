#include "nitro_onnx/vision_camera/camera_frame.hpp"

namespace nitro_onnx::vision_camera {

CameraFrame::CameraFrame(std::unique_ptr<vision::IFrameLease> lease,
                         vision::FrameMetadata metadata, std::uint64_t deadlineNs)
    : lease_(std::move(lease)), metadata_(std::move(metadata)), deadlineNs_(deadlineNs) {}

vision::FrameAccess CameraFrame::beginAccess(std::uint64_t nowNs) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_ || lease_ == nullptr) return vision::FrameAccess{};
  if (nowNs >= deadlineNs_) {
    // Expiry ends the handle here rather than at the next tick: the first caller
    // to notice must not be able to read pixels past the deadline.
    lease_.reset();
    closed_ = true;
    return vision::FrameAccess{};
  }
  return lease_->beginAccess();
}

void CameraFrame::close() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (closed_) return;
  closed_ = true;
  lease_.reset();
}

bool CameraFrame::closed() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return closed_;
}

bool CameraFrame::expired(std::uint64_t nowNs) const {
  std::lock_guard<std::mutex> lock(mutex_);
  return closed_ || nowNs >= deadlineNs_;
}

std::uint64_t CameraFrame::deadlineNs() const { return deadlineNs_; }

vision::FrameMetadata CameraFrame::metadata() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return metadata_;
}

}  // namespace nitro_onnx::vision_camera
