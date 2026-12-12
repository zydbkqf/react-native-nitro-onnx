// The load state every text object shares, and the rollback that keeps a failed
// load retryable.
//
// This is here rather than in the objects because the objects need NitroModules to
// build, while the rule that broke does not: `Loading` is claimed synchronously
// (the state check has to happen before any I/O, and before any config validation
// that must not outrank ALREADY_LOADED) and everything that follows can throw.
// A throw that escapes with the state still at `Loading` leaves the object
// answering LOAD_IN_PROGRESS for the rest of its life - a broken package the
// caller cannot recover from even after fixing it.
//
// The cases below are the paths: claim and release, claim and throw, claim while
// already claimed, and the ordering rule that release() comes *after* the task is
// scheduled rather than before it.

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <mutex>
#include <string>

#include "LoadState.hpp"
#include "TextErrors.hpp"

using nitro::onnx::text::LoadClaim;
using nitro::onnx::text::LoadState;
using nitro::onnx::text::TextErrorCode;
using nitro::onnx::text::TextException;

namespace {

int failures = 0;

void check(bool condition, const std::string& what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

/** Runs a claim inside a scope that throws, and reports the state afterwards. */
std::string stateAfterThrow(std::mutex& mutex, LoadState& state) {
  try {
    LoadClaim claim(mutex, state);
    // Stands for the synchronous reads in a load(): a bundle that declares a unit
    // and cannot produce the bytes, a ModelPath that does not exist.
    throw TextException(TextErrorCode::AssetNotFound, "dict/en/en_US.dic is not in the asset manifest");
  } catch (const TextException&) {
  }
  return state == LoadState::Idle ? "idle" : "not-idle";
}

std::string claimCode(std::mutex& mutex, LoadState& state) {
  try {
    LoadClaim claim(mutex, state);
  } catch (const TextException& error) {
    return nitro::onnx::text::textErrorCodeName(error.code());
  }
  return "";
}

/** The shape of a load(): claim, do the synchronous work, schedule, release. */
void loadShape(std::mutex& mutex, LoadState& state, const std::function<void()>& schedule) {
  LoadClaim claim(mutex, state);
  schedule();  // Promise::async(...): allocates, may start the pool, may refuse
  claim.release();
}

}  // namespace

int main() {
  std::mutex mutex;

  // 1. The happy path: the claim owns Loading until the caller releases it, and the
  //    destructor then leaves the state alone - the async body settles it to Loaded.
  {
    LoadState state = LoadState::Idle;
    {
      LoadClaim claim(mutex, state);
      check(state == LoadState::Loading, "a claim takes Loading");
      claim.release();
    }
    check(state == LoadState::Loading, "a released claim does not revert the state");
  }

  // 2. The broken-package path: something throws before the Promise exists, so the
  //    state has to come back to Idle by itself.
  {
    LoadState state = LoadState::Idle;
    check(stateAfterThrow(mutex, state) == "idle", "a throw inside the claim reverts Loading to Idle");
    check(state == LoadState::Idle, "the revert is visible to the next caller");
    // The retry the revert exists for: the same object accepts a second load()
    // instead of reporting LOAD_IN_PROGRESS forever.
    check(claimCode(mutex, state).empty(), "a load after a failed one is accepted");
    check(state == LoadState::Idle, "the retry's claim reverted on its own scope exit");
  }

  // 3. A claim that neither releases nor throws still cannot leave Loading behind:
  //    an early return is a failed load like any other.
  {
    LoadState state = LoadState::Idle;
    {
      LoadClaim claim(mutex, state);
    }
    check(state == LoadState::Idle, "an unreleased claim reverts on scope exit");
  }

  // 4. The three rejections, with the codes the JS layer already distinguishes.
  {
    LoadState state = LoadState::Loading;
    check(claimCode(mutex, state) == "LOAD_IN_PROGRESS", "a second load during Loading is LOAD_IN_PROGRESS");
    check(state == LoadState::Loading, "a rejected second load leaves the first one alone");

    state = LoadState::Loaded;
    check(claimCode(mutex, state) == "ALREADY_LOADED", "a load on a loaded object is ALREADY_LOADED");
    check(state == LoadState::Loaded, "a rejected load does not unload the object");

    state = LoadState::Unloading;
    check(claimCode(mutex, state) == "LOAD_IN_PROGRESS", "a load during an unload is LOAD_IN_PROGRESS");

    state = LoadState::Idle;
    check(claimCode(mutex, state).empty(), "an idle object accepts a load");
  }

  // 5. Scheduling is the last thing that can throw, and release() has to come after
  //    it. A pool that is stopping refuses the task synchronously; releasing first
  //    would leave the state at Loading with no task coming to settle it, which is
  //    the same wedge as an unguarded read. Moving release() above the schedule()
  //    call in loadShape() makes this case fail, which is the point of writing the
  //    shape down here.
  {
    LoadState state = LoadState::Idle;
    bool threw = false;
    try {
      loadShape(mutex, state, []() {
        // Not a TextException: the pool's refusal is a std::runtime_error, and a
        // failing `new` a std::bad_alloc. Neither is this class's vocabulary.
        throw std::runtime_error("Cannot queue the given task - the ThreadPool has already been stopped!");
      });
    } catch (...) {
      threw = true;
    }
    check(threw, "a scheduling failure reaches the caller");
    check(state == LoadState::Idle, "a scheduling failure in the claim reverts Loading to Idle");
    check(claimCode(mutex, state).empty(), "and the object accepts a retry");
    // The retry above left Loading behind; put it back so the last case starts clean.
    {
      LoadClaim claim(mutex, state);
    }
  }

  // 6. The destructor only reverts its own state: once the task exists, the body
  //    owns the outcome, and a body that already settled to Loaded must not be
  //    rewritten to Idle by the claim going out of scope.
  {
    LoadState state = LoadState::Idle;
    {
      LoadClaim claim(mutex, state);
      claim.release();
      // Stands for the async body finishing first - it can, the pool is already
      // running when load() returns.
      state = LoadState::Loaded;
    }
    check(state == LoadState::Loaded, "a later Loaded survives the claim's destructor");
  }

  if (failures != 0) {
    std::fprintf(stderr, "load_claim_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("load_claim_test: OK\n");
  return 0;
}