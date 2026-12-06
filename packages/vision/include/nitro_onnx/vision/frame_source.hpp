#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>

#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/frame_info.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/pixel_format.hpp"

namespace nitro_onnx::vision {

// Everything a cross-package consumer needs to know about a frame *without*
// touching its pixels. Deliberately has no view and no native handle: pixel
// access is a separate, bounded right (FrameAccess), so a caller cannot stash
// this value and read memory after the frame is gone.
struct FrameMetadata {
  std::int32_t width = 0;
  std::int32_t height = 0;
  PixelFormat format = PixelFormat::Unknown;
  FrameOrientation orientation = FrameOrientation::Up;
  std::optional<YuvMatrix> yuv;
  std::uint64_t timestampNs = 0;
  std::uint64_t sequence = 0;
};

// What an adapter must do when an access ends. Kept as a virtual call instead of
// a std::function so the release path cannot allocate and cannot throw; adapters
// implement it to unlock CVPixelBuffer, close ImageProxy, drop a JNI global ref.
class FrameRelease {
public:
  FrameRelease() = default;
  FrameRelease(const FrameRelease&) = delete;
  FrameRelease& operator=(const FrameRelease&) = delete;
  virtual ~FrameRelease() = default;
  virtual void release() noexcept = 0;
};

// RAII access to one frame's pixels.
//
// Move-only: two guards on the same frame would let one release fire while the
// other still reads. A moved-from guard is empty *by value*, so a stale `view()`
// returns a null view instead of dangling pixels.
class FrameAccess {
public:
  FrameAccess() noexcept = default;

  FrameAccess(ImageView view, FrameMetadata metadata, std::unique_ptr<FrameRelease> release) noexcept
      : view_(view), metadata_(std::move(metadata)), release_(std::move(release)) {}

  ~FrameAccess() { reset(); }

  FrameAccess(FrameAccess&& other) noexcept { *this = std::move(other); }

  FrameAccess& operator=(FrameAccess&& other) noexcept {
    if (this != &other) {
      // Release whatever this guard already holds before taking over the other's
      // guard, otherwise the previous release never runs.
      reset();
      view_ = other.view_;
      metadata_ = std::move(other.metadata_);
      release_ = std::move(other.release_);
      other.view_ = ImageView{};
      other.metadata_ = FrameMetadata{};
    }
    return *this;
  }

  FrameAccess(const FrameAccess&) = delete;
  FrameAccess& operator=(const FrameAccess&) = delete;

  // Valid while a release is still owned. After reset()/move-out this is false
  // and view() is a null view.
  bool valid() const noexcept { return release_ != nullptr; }

  // Only usable while this guard is alive and on the current thread; do not
  // store the reference or its plane pointers. Copy instead: ImageView is a
  // value type and cheap.
  const ImageView& view() const noexcept { return view_; }

  // Free to copy and to keep: it carries no pixel access.
  const FrameMetadata& metadata() const noexcept { return metadata_; }

  // Ends the access early. Idempotent.
  void reset() noexcept {
    if (release_ != nullptr) {
      release_->release();
      release_.reset();
    }
    view_ = ImageView{};
    metadata_ = FrameMetadata{};
  }

private:
  ImageView view_{};
  FrameMetadata metadata_{};
  std::unique_ptr<FrameRelease> release_{};
};

// The one interface a frame provider has to implement for Vision to accept its
// frames. Vision owns this type and providers may live in another shared library,
// so the visibility rules are part of the contract: the class is exported
// (NITRO_ONNX_VISION_API), its destructor is out-of-line so vtable and typeinfo
// have exactly one definition, and callers must build with the same typeinfo
// visibility settings — hiding it on one side is what makes a cross-library
// dynamic_cast fail without a diagnostic.
class NITRO_ONNX_VISION_API IFrameLease {
public:
  IFrameLease() = default;
  IFrameLease(const IFrameLease&) = delete;
  IFrameLease& operator=(const IFrameLease&) = delete;

  // Out-of-line: this is the key function that pins vtable and typeinfo to one
  // definition in the Vision library. Do not inline it.
  virtual ~IFrameLease();

  // Acquires a bounded access. Must not block on the producer; a provider that
  // cannot hand out pixels right now returns an invalid FrameAccess.
  virtual FrameAccess beginAccess() = 0;
};

// The common provider shape: "I hold a buffer, hand out views over it, and the
// buffer is released when nobody can reach it any more".
//
// Ownership is a shared_ptr graph on purpose. A lease that is destroyed while an
// access is still live does not release the pixels: the access itself keeps the
// state alive, so a late reader can never touch freed memory. Providers (Android
// ImageProxy, iOS CVPixelBuffer) only supply an owner whose deleter closes the
// platform object.
class FrameLeaseSource final : public IFrameLease {
public:
  FrameLeaseSource(std::shared_ptr<void> owner, ImageView view, FrameMetadata metadata)
      : state_(std::make_shared<State>(std::move(owner), view, std::move(metadata))) {}

  FrameAccess beginAccess() override {
    if (state_ == nullptr) return FrameAccess{};
    return FrameAccess(state_->view, state_->metadata, std::make_unique<Guarded>(state_));
  }

  // Gives up the lease itself. Already-issued accesses stay valid; the pixels are
  // freed after the last of them is gone, and beginAccess() returns an invalid
  // access from then on.
  void detach() noexcept { state_.reset(); }

  bool live() const noexcept { return state_ != nullptr; }

private:
  struct State {
    State(std::shared_ptr<void> owner, ImageView viewIn, FrameMetadata metadataIn)
        : owner(std::move(owner)), view(viewIn), metadata(std::move(metadataIn)) {}
    // Declared first so it is destroyed last: the view must not outlive it.
    std::shared_ptr<void> owner;
    ImageView view;
    FrameMetadata metadata;
  };

  // One access = one reference on the state. Releasing the access drops it, and
  // the state (and therefore the platform close) runs when the count reaches zero.
  struct Guarded final : FrameRelease {
    explicit Guarded(std::shared_ptr<State> stateIn) : state(std::move(stateIn)) {}
    void release() noexcept override { state.reset(); }
    std::shared_ptr<State> state;
  };

  std::shared_ptr<State> state_;
};

}  // namespace nitro_onnx::vision
