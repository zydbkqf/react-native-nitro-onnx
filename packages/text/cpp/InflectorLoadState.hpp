#pragma once

#include <mutex>

#include "TextErrors.hpp"

namespace nitro::onnx::text {

// The inflector's load state. Declared outside the object because the part worth
// testing is not the enum but the transition: `Loading` is claimed synchronously,
// and any throw between the claim and the async body has to put it back to `Idle`.
//
// The failure this exists for is a broken package. A bundle that declares
// `dict-spell-en` and cannot produce the bytes makes the read throw before the
// Promise is created; without the rollback the object would answer
// LOAD_IN_PROGRESS for the rest of its life, so fixing the packaging would not help
// and `isLoaded()` would never be able to say false again.
enum class InflectorLoadState { Idle, Loading, Loaded, Unloading };

// Claims `Loading` for one load() call and gives it back if the call throws first.
//
// The three rejections keep the codes and messages the JS layer has always seen:
// two loads at once, a second load on a loaded object, and a load during an unload.
class LoadClaim {
 public:
  LoadClaim(std::mutex& mutex, InflectorLoadState& state) : mutex_(mutex), state_(state) {
    std::unique_lock lock(mutex_);
    if (state_ == InflectorLoadState::Loading) {
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    }
    if (state_ == InflectorLoadState::Loaded) {
      throw TextException(TextErrorCode::AlreadyLoaded, "already loaded");
    }
    if (state_ == InflectorLoadState::Unloading) {
      throw TextException(TextErrorCode::LoadInProgress, "an unload is still in progress");
    }
    state_ = InflectorLoadState::Loading;
  }

  ~LoadClaim() {
    if (released_) return;
    std::unique_lock lock(mutex_);
    // Only the claim's own state is reverted: if anything else moved it (it cannot
    // today, but the destructor runs on every path) the later state is the truthful
    // one and must not be overwritten with Idle.
    if (state_ == InflectorLoadState::Loading) state_ = InflectorLoadState::Idle;
  }

  LoadClaim(const LoadClaim&) = delete;
  LoadClaim& operator=(const LoadClaim&) = delete;

  // The rest of the call owns the state now; it settles to Loaded in the async body.
  void release() noexcept { released_ = true; }

 private:
  std::mutex& mutex_;
  InflectorLoadState& state_;
  bool released_ = false;
};

}  // namespace nitro::onnx::text