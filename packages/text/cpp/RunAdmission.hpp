#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>

#include "LoadState.hpp"
#include "TextErrors.hpp"

// Admission and the unload transition must share one mutex. Checking "is it
// loaded?" and taking the in-flight reservation separately leaves a window in
// which unload() can flip the state to Unloading and free the engine (or the
// tokenizer adapter) under a task that just reserved itself.
//
// The helpers are templates over the owning class's State enum so every text
// object runs the exact same protocol without duplicating the lock dance.

namespace nitro::onnx::text {

template <typename State>
inline void admitRun(std::mutex& mutex, State& state, std::atomic<int>& inFlight) {
  std::unique_lock lock(mutex);
  switch (state) {
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    case State::Loaded:
      break;
    case State::Unloading:
      throw TextException(TextErrorCode::UnloadInFlight, "an unload is still in progress");
    default:
      throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
  }
  if (inFlight.load() != 0) {
    throw TextException(TextErrorCode::RunInProgress, "another task is still running");
  }
  inFlight.store(1);
}

inline void releaseRun(std::atomic<int>& inFlight) {
  inFlight.fetch_sub(1);
}

// Read-only admission for diagnostic getters such as executionEvidence(): a
// run in flight must finish before the final profiling evidence is read back.
// Throws RunInProgress without reserving a counter; call under the owning mutex.
inline void assertNoRunInFlight(std::atomic<int>& inFlight) {
  if (inFlight.load() != 0) {
    throw TextException(TextErrorCode::RunInProgress,
                        "a task is still running; read evidence after it completes");
  }
}

// Returns false for an idle object (nothing to tear down), throws for a run in
// flight or a transition already under way, and otherwise moves the object to
// Unloading so no run can be admitted from here on. The revert that covers a
// failed async submission lives in UnloadClaim; prefer the claim directly in
// an unload() implementation that schedules a worker.
template <typename State>
inline bool beginUnload(std::mutex& mutex, State& state, std::atomic<int>& inFlight) {
  std::unique_lock lock(mutex);
  if (inFlight.load() != 0) {
    throw TextException(TextErrorCode::RunInProgress, "a task is still running");
  }
  switch (state) {
    case State::Idle:
      return false;
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    case State::Unloading:
      throw TextException(TextErrorCode::UnloadInFlight, "an unload is still in progress");
    default:
      state = State::Unloading;
      return true;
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
    if (held) {
      counter.fetch_sub(1);
    }
  }
  void release() { held = false; }
};

// Creates the worker Promise and then hands the reservation to it. Capturing
// the lambda, copying its arguments or constructing the Promise can throw, and
// none of those paths may leave the object reserved.
//
// This relies on Promise::async returning only once the task is actually queued:
// ThreadPool::run pushes the task last and nothing after the push throws, so a
// throw out of async means no worker will ever construct its RunGuard and the
// two guards can never both decrement. Re-check this if Nitro changes
// Promise::async or ThreadPool::run.
template <typename PromiseT, typename Fn>
inline std::shared_ptr<PromiseT> spawnAdmitted(SyncRunGuard& sync, Fn&& fn) {
  auto promise = PromiseT::async(std::forward<Fn>(fn));
  sync.release();
  return promise;
}

template <typename State>
inline void finishUnload(std::mutex& mutex, State& state) {
  std::unique_lock lock(mutex);
  state = State::Idle;
}

}  // namespace nitro::onnx::text
