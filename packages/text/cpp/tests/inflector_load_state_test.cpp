// The inflector's load state, and the rollback that keeps a failed load retryable.
//
// This is here rather than in the object because the object needs NitroModules to
// build, while the rule that broke does not: `Loading` is claimed synchronously
// (the state check has to happen before any I/O) and the reads that follow can
// throw. A throw that escapes with the state still at `Loading` leaves the object
// answering LOAD_IN_PROGRESS for the rest of its life - a broken package that the
// caller cannot recover from even after fixing it. The tests below are the three
// paths: claim and release, claim and throw, claim while already claimed.

#include <cstdio>
#include <mutex>
#include <string>

#include "InflectorLoadState.hpp"
#include "TextErrors.hpp"

using nitro::onnx::text::InflectorLoadState;
using nitro::onnx::text::LoadClaim;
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
std::string stateAfterThrow(std::mutex& mutex, InflectorLoadState& state) {
  try {
    LoadClaim claim(mutex, state);
    // Stands for readParadigmBytes()/readLexiconBytes(): a synchronous throw
    // upstream of the Promise.
    throw TextException(TextErrorCode::AssetNotFound, "dict/en/en_US.dic is not in the asset manifest");
  } catch (const TextException&) {
  }
  return state == InflectorLoadState::Idle ? "idle" : "not-idle";
}

std::string claimCode(std::mutex& mutex, InflectorLoadState& state) {
  try {
    LoadClaim claim(mutex, state);
  } catch (const TextException& error) {
    return nitro::onnx::text::textErrorCodeName(error.code());
  }
  return "";
}

}  // namespace

int main() {
  std::mutex mutex;

  // 1. The happy path: the claim owns Loading until the caller releases it, and the
  //    destructor then leaves the state alone - the async body settles it to Loaded.
  {
    InflectorLoadState state = InflectorLoadState::Idle;
    {
      LoadClaim claim(mutex, state);
      check(state == InflectorLoadState::Loading, "a claim takes Loading");
      claim.release();
    }
    check(state == InflectorLoadState::Loading, "a released claim does not revert the state");
  }

  // 2. The broken-package path: something throws before the Promise exists, so the
  //    state has to come back to Idle by itself.
  {
    InflectorLoadState state = InflectorLoadState::Idle;
    check(stateAfterThrow(mutex, state) == "idle", "a throw inside the claim reverts Loading to Idle");
    check(state == InflectorLoadState::Idle, "the revert is visible to the next caller");
    // The retry the revert exists for: the same object accepts a second load()
    // instead of reporting LOAD_IN_PROGRESS forever.
    check(claimCode(mutex, state).empty(), "a load after a failed one is accepted");
    check(state == InflectorLoadState::Idle, "the retry's claim reverted on its own scope exit");
  }

  // 3. A claim that neither releases nor throws still cannot leave Loading behind:
  //    an early return is a failed load like any other.
  {
    InflectorLoadState state = InflectorLoadState::Idle;
    {
      LoadClaim claim(mutex, state);
    }
    check(state == InflectorLoadState::Idle, "an unreleased claim reverts on scope exit");
  }

  // 4. The three rejections, with the codes the JS layer already distinguishes.
  {
    InflectorLoadState state = InflectorLoadState::Loading;
    check(claimCode(mutex, state) == "LOAD_IN_PROGRESS", "a second load during Loading is LOAD_IN_PROGRESS");
    check(state == InflectorLoadState::Loading, "a rejected second load leaves the first one alone");

    state = InflectorLoadState::Loaded;
    check(claimCode(mutex, state) == "ALREADY_LOADED", "a load on a loaded object is ALREADY_LOADED");
    check(state == InflectorLoadState::Loaded, "a rejected load does not unload the object");

    state = InflectorLoadState::Unloading;
    check(claimCode(mutex, state) == "LOAD_IN_PROGRESS", "a load during an unload is LOAD_IN_PROGRESS");

    state = InflectorLoadState::Idle;
    check(claimCode(mutex, state).empty(), "an idle object accepts a load");
  }

  if (failures != 0) {
    std::fprintf(stderr, "inflector_load_state_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("inflector_load_state_test: OK\n");
  return 0;
}