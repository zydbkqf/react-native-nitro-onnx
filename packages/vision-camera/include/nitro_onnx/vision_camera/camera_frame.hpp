#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

#include "nitro_onnx/vision_camera/export.hpp"
#include "nitro_onnx/vision/frame_source.hpp"
#include "nitro_onnx/vision_camera/frame_policy.hpp"

namespace nitro_onnx::vision_camera {

// The JS-visible handle around one frame. It owns the platform lease, answers
// beginAccess() while it is alive and before its deadline, and gives the lease
// up exactly once on close() or expiry.
//
// Accesses already issued stay valid after close(): the platform pixels are
// released by the lease itself, after the last of them is gone. That is why
// close() never has to wait for in-flight inference.
class NITRO_ONNX_VISION_CAMERA_API CameraFrame {
public:
  CameraFrame(std::unique_ptr<vision::IFrameLease> lease, vision::FrameMetadata metadata,
              std::uint64_t deadlineNs);

  CameraFrame(const CameraFrame&) = delete;
  CameraFrame& operator=(const CameraFrame&) = delete;
  ~CameraFrame() = default;

  // Invalid access once closed or past the deadline; the caller reports
  // FrameExpired and counts it.
  vision::FrameAccess beginAccess(std::uint64_t nowNs);

  // Idempotent. Only forbids new accesses; issued ones keep the pixels alive.
  void close();

  bool closed() const;
  bool expired(std::uint64_t nowNs) const;
  std::uint64_t deadlineNs() const;

  // Copies: carries no pixel access, safe to keep.
  vision::FrameMetadata metadata() const;

private:
  mutable std::mutex mutex_;
  std::unique_ptr<vision::IFrameLease> lease_;
  vision::FrameMetadata metadata_;
  const std::uint64_t deadlineNs_;
  bool closed_ = false;
};

}  // namespace nitro_onnx::vision_camera
