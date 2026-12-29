#pragma once

#include <atomic>
#include <mutex>

#include "TabularErrors.hpp"

namespace nitro::onnx::tabular {

// Session lifecycle states (design §9.2):
//
//   Created --load--> Loading --ok--> Loaded --unload--> Unloading
//      ^                  |              |                    |
//      |                  +--fail--> Created                 | cleanup
//      |                                          complete --> Unloaded
//      +--load--> Loading  (Unloaded reloads the same way)
//
// `Unloading` means the teardown has started but the async cleanup has not
// finished yet. The session must not admit a new load until it reaches
// Unloaded; otherwise a reload could attach a new session that the stale
// cleanup then tears down, leaving state and engine resources out of sync.
//
// `load / predict / unload` share one admission mutex and a single in-flight
// counter (§13): one async operation at a time on a given session; different
// session objects do not interfere.
enum class TabularLoadState { Created, Loading, Loaded, Unloading, Unloaded, Failed };

// Claims `Loading` for one load() call. The claim must be the first statement
// of load(), so a second concurrent load answers LOAD_IN_PROGRESS regardless
// of its arguments (§9.2). If the call throws before the async body takes
// over, the destructor reverts the claim so the object never wedges in Loading.
class LoadClaim {
 public:
  LoadClaim(std::mutex& mutex, TabularLoadState& state) : mutex_(mutex), state_(state) {
    std::unique_lock lock(mutex_);
    switch (state_) {
      case TabularLoadState::Loading:
      case TabularLoadState::Unloading:
        throw TabularException(TabularErrorCode::LoadInProgress, "a load/unload is still in progress");
      case TabularLoadState::Loaded:
        throw TabularException(TabularErrorCode::AlreadyLoaded, "already loaded");
      case TabularLoadState::Failed:
        // A load that failed may only retry once its resources are cleaned up
        // and the state has moved back to Created (§9.2).
        throw TabularException(TabularErrorCode::LoadInProgress,
                               "previous load failure has not been cleaned up");
      case TabularLoadState::Created:
      case TabularLoadState::Unloaded:
        state_ = TabularLoadState::Loading;
        break;
    }
  }

  ~LoadClaim() {
    if (released_) return;
    std::unique_lock lock(mutex_);
    // Only revert our own claim: if something else moved the state after this
    // claim, the later state is the truthful one and must not be overwritten.
    if (state_ == TabularLoadState::Loading) state_ = TabularLoadState::Created;
  }

  LoadClaim(const LoadClaim&) = delete;
  LoadClaim& operator=(const LoadClaim&) = delete;

  // The async body now owns the state; it settles to Loaded, or back to
  // Created after a Failed cleanup.
  void release() noexcept { released_ = true; }

 private:
  std::mutex& mutex_;
  TabularLoadState& state_;
  bool released_ = false;
};

// Owns a successful beginUnload() transition. `beginUnload` already moved the
// session to Unloading; if the async teardown task fails to be created (a sync
// throw before the body ever runs), the destructor reverts the state to Loaded
// so the session is not wedged in Unloading forever. Once the async task is
// handed off, `release()` drops the synchronous rollback; the body is then
// responsible for settling to Unloaded (§9.2, §13).
class UnloadClaim {
 public:
  UnloadClaim(std::mutex& mutex, TabularLoadState& state) : mutex_(mutex), state_(state) {}

  ~UnloadClaim() {
    if (released_) return;
    std::unique_lock lock(mutex_);
    if (state_ == TabularLoadState::Unloading) state_ = TabularLoadState::Loaded;
  }

  UnloadClaim(const UnloadClaim&) = delete;
  UnloadClaim& operator=(const UnloadClaim&) = delete;

  void release() noexcept { released_ = true; }

 private:
  std::mutex& mutex_;
  TabularLoadState& state_;
  bool released_ = false;
};

// Reserves a predict call on the session. Only Loaded admits a run; a load in
// flight answers LOAD_IN_PROGRESS, every other state NOT_LOADED, and a session
// already running answers RUN_IN_PROGRESS (single-flight, §13).
inline void admitRun(std::mutex& mutex, TabularLoadState& state, std::atomic<int>& inFlight) {
  std::unique_lock lock(mutex);
  switch (state) {
    case TabularLoadState::Loading:
      throw TabularException(TabularErrorCode::LoadInProgress, "a load is still in progress");
    case TabularLoadState::Loaded:
      break;
    default:
      throw TabularException(TabularErrorCode::NotLoaded, "load() has not completed");
  }
  if (inFlight.load() != 0) {
    throw TabularException(TabularErrorCode::RunInProgress, "another task is still running");
  }
  inFlight.store(1);
}

inline void releaseRun(std::atomic<int>& inFlight) { inFlight.fetch_sub(1); }

// Read-only admission for diagnostic getters such as executionEvidence(): a
// run in flight must finish before the final profiling evidence is read back.
// Throws RUN_IN_PROGRESS without reserving anything; call under the owning mutex.
inline void assertNoRunInFlight(std::atomic<int>& inFlight) {
  if (inFlight.load() != 0) {
    throw TabularException(TabularErrorCode::RunInProgress,
                           "a task is still running; read evidence after it completes");
  }
}

// Owns the admission reservation for the synchronous phase of a call: every
// throw between admission and handing the task to the worker releases it.
struct SyncRunGuard {
  std::atomic<int>& counter;
  bool held = true;

  explicit SyncRunGuard(std::atomic<int>& counter) : counter(counter) {}

  SyncRunGuard(const SyncRunGuard&) = delete;
  SyncRunGuard& operator=(const SyncRunGuard&) = delete;
  SyncRunGuard(SyncRunGuard&&) = delete;
  SyncRunGuard& operator=(SyncRunGuard&&) = delete;

  ~SyncRunGuard() {
    if (held) counter.fetch_sub(1);
  }
  void release() { held = false; }
};

// Creates the worker Promise and then hands the reservation to it. Capturing
// the lambda, copying its arguments or constructing the Promise can throw, and
// none of those paths may leave the object reserved.
template <typename PromiseT, typename Fn>
inline std::shared_ptr<PromiseT> spawnAdmitted(SyncRunGuard& sync, Fn&& fn) {
  auto promise = PromiseT::async(std::forward<Fn>(fn));
  sync.release();
  return promise;
}

// Marks the unload transition finished. The async teardown has run at this
// point; Unloading settles to Unloaded so a later load can proceed.
inline void finishUnload(std::mutex& mutex, TabularLoadState& state) {
  std::unique_lock lock(mutex);
  if (state == TabularLoadState::Unloading) state = TabularLoadState::Unloaded;
}

// Begins an unload transition. Returns true when the session was Loaded and
// the caller owns the teardown; false for the idempotent no-op on Created /
// Unloaded / Unloading (§9.2, §13: repeated unload does NOT throw NOT_LOADED).
// Throws when a run is in flight, when a load is in flight, or while a Failed
// session has not been cleaned up.
inline bool beginUnload(std::mutex& mutex, TabularLoadState& state, std::atomic<int>& inFlight) {
  std::unique_lock lock(mutex);
  switch (state) {
    case TabularLoadState::Created:
    case TabularLoadState::Unloaded:
    case TabularLoadState::Unloading:
      return false;
    case TabularLoadState::Loading:
      throw TabularException(TabularErrorCode::LoadInProgress, "a load is still in progress");
    case TabularLoadState::Failed:
      throw TabularException(TabularErrorCode::LoadInProgress,
                             "previous load failure has not been cleaned up");
    case TabularLoadState::Loaded:
      break;
  }
  if (inFlight.load() != 0) {
    throw TabularException(TabularErrorCode::UnloadInFlight, "a task is still running");
  }
  state = TabularLoadState::Unloading;
  return true;
}

}  // namespace nitro::onnx::tabular
