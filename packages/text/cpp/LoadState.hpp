#pragma once

#include <atomic>
#include <mutex>

#include "TextErrors.hpp"

namespace nitro::onnx::text {

// The load state every text object shares: Idle -> Loading -> Loaded, and
// Loaded -> Unloading -> Idle on the way back.
//
// One enum rather than twenty private copies, because the enum was never the
// interesting part: the transition is. `Loading` is claimed synchronously in
// load(), and every throw between that claim and a scheduled task has to put it
// back to `Idle`, or the object answers LOAD_IN_PROGRESS for the rest of its
// life - fixing the cause would not help, and `isLoaded()` could never say
// false again.
enum class LoadState { Idle, Loading, Loaded, Unloading };

// Claims `Loading` for one load() call and gives it back if the call throws
// before the state is handed over.
//
// The windows this covers, all synchronous and all real:
//   - a file read: a bundle that declares a unit and cannot produce it, a bad
//     ModelPath, a dictionary that parses to nothing;
//   - `new Promise()` failing (std::bad_alloc);
//   - `ThreadPool::shared()` starting its worker on first use (std::system_error);
//   - `ThreadPool::run()` refusing the task once the pool is stopping
//     ("Cannot queue the given task - the ThreadPool has already been stopped!");
//   - config validation that runs after the claim, where the object is already
//     Loading but the caller has not been given a promise yet.
//
// Scheduling is why release() must come *after* `Promise::async(...)` returns.
// Releasing first leaves that throw with the state stuck at Loading, which is the
// same wedge as an unguarded read, only rarer.
//
// A failure inside the async body is not this class's job: by then the body owns
// the state and resets it before rejecting. Neither is a load() racing an
// unload(): unload() refuses to start while the state is Loading, and the task
// holds a shared_ptr to the object, so the object outlives the body it started.
//
// Ordering rule: the claim comes before the arguments. Every load() takes the
// claim as its first statement, so a second load() on a loaded object answers
// ALREADY_LOADED no matter what config it carries, and a load() during an
// unload answers LOAD_IN_PROGRESS for the same reason. Validating first would
// make the answer depend on the argument (a loaded CJK checker handed a bad
// language would say CONFIG_INVALID), which is a second, undocumented ordering
// the caller would have to learn. An invalid config still fails a load() that
// could actually proceed, and the claim reverts to Idle so the call is
// retryable. `scripts/check-load-order.mjs` enforces the rule; the exceptions
// are the two objects with no ALREADY_LOADED at all - NitroTextSummarizer, whose
// load() re-commits config and is idempotent, and NitroTextTokenizerUnsupported,
// whose every call rejects.
//
// The rejections keep the codes and messages the JS layer has always seen: two
// loads at once, a second load on a loaded object, and a load during an unload.
class LoadClaim {
 public:
  LoadClaim(std::mutex& mutex, LoadState& state) : mutex_(mutex), state_(state) {
    std::unique_lock lock(mutex_);
    if (state_ == LoadState::Loading) {
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    }
    if (state_ == LoadState::Loaded) {
      throw TextException(TextErrorCode::AlreadyLoaded, "already loaded");
    }
    if (state_ == LoadState::Unloading) {
      throw TextException(TextErrorCode::LoadInProgress, "an unload is still in progress");
    }
    state_ = LoadState::Loading;
  }

  ~LoadClaim() {
    if (released_) return;
    std::unique_lock lock(mutex_);
    // Only the claim's own state is reverted: if anything else moved it (it
    // cannot today, but the destructor runs on every path) the later state is
    // the truthful one and must not be overwritten with Idle.
    if (state_ == LoadState::Loading) state_ = LoadState::Idle;
  }

  LoadClaim(const LoadClaim&) = delete;
  LoadClaim& operator=(const LoadClaim&) = delete;

  // The rest of the call owns the state now; it settles to Loaded in the async
  // body, or back to Idle if that body rejects.
  void release() noexcept { released_ = true; }

 private:
  std::mutex& mutex_;
  LoadState& state_;
  bool released_ = false;
};

// The release-side mirror of `LoadClaim`. `beginUnload` flips the object to
// `Unloading`; if the async cleanup then fails to get scheduled (the pool is
// stopping, it cannot start a worker, or `new` fails), nothing ever runs to
// settle the state back to `Idle`. The object would answer UNLOAD_IN_FLIGHT for
// the rest of its life, the same permanent wedge as a load stuck at Loading.
//
// The claim owns the `Unloading` transition: on scope exit it reverts back to
// `Loaded` unless the task was successfully handed to a worker and `release()`
// was called first. `empty()` means the object was Idle and there was nothing
// to tear down.
class UnloadClaim {
 public:
  UnloadClaim(std::mutex& mutex, LoadState& state, std::atomic<int>& inFlight)
      : mutex_(mutex), state_(state) {
    std::unique_lock lock(mutex_);
    if (inFlight.load() != 0) {
      throw TextException(TextErrorCode::RunInProgress, "a task is still running");
    }
    switch (state_) {
      case LoadState::Idle:
        empty_ = true;
        return;
      case LoadState::Loading:
        throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
      case LoadState::Unloading:
        throw TextException(TextErrorCode::UnloadInFlight, "an unload is still in progress");
      case LoadState::Loaded:
        break;
    }
    state_ = LoadState::Unloading;
    held_ = true;
  }

  ~UnloadClaim() {
    if (!held_) return;
    std::unique_lock lock(mutex_);
    // Only revert the claim's own transition: if the body already settled the
    // state (to Idle), the later state is the truthful one and must not be
    // rewritten to Loaded.
    if (state_ == LoadState::Unloading) state_ = LoadState::Loaded;
  }

  UnloadClaim(const UnloadClaim&) = delete;
  UnloadClaim& operator=(const UnloadClaim&) = delete;

  // The async body owns the outcome from here on; the destructor must not revert.
  void release() noexcept { held_ = false; }

  bool empty() const noexcept { return empty_; }

 private:
  std::mutex& mutex_;
  LoadState& state_;
  bool held_ = false;
  bool empty_ = false;
};

}  // namespace nitro::onnx::text