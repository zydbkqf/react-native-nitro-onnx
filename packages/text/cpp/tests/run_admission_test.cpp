// Run admission vs. unload on real threads (§8.0 lifecycle). These calls all
// share one mutex in production; this test drives the same helpers with two
// threads and checks the two states never overlap.

#include "RunAdmission.hpp"
#include "TextErrors.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <thread>
#include <type_traits>

using namespace nitro::onnx::text;

namespace {

// The guard owns exactly one decrement of the reservation; copying or moving it
// would hand that responsibility to a second owner and underflow the counter.
static_assert(!std::is_copy_constructible_v<SyncRunGuard>);
static_assert(!std::is_move_constructible_v<SyncRunGuard>);
static_assert(std::is_default_constructible_v<SyncRunGuard> == false);

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

// Mirrors the members each text object keeps: one mutex, one state, one count.
struct Gate {
  std::mutex mutex;
  enum class State { Idle, Loading, Loaded, Unloading };
  State state = State::Loaded;
  std::atomic<int> inFlight{0};
};

template <typename Fn>
std::string reject(Fn&& fn) {
  try {
    fn();
    return "";
  } catch (const TextException& error) {
    return textErrorCodeName(error.code());
  }
}

// Spins both workers onto the barrier so the calls really overlap.
struct Rendezvous {
  std::atomic<int> arrived{0};
  std::atomic<bool> go{false};
  void wait() {
    arrived.fetch_add(1);
    while (!go.load()) {
      std::this_thread::yield();
    }
  }
  void release() {
    while (arrived.load() != 2) {
      std::this_thread::yield();
    }
    go.store(true);
  }
};

}  // namespace

int main() {
  // 1. A run is admitted, then unload must refuse.
  {
    Gate gate;
    admitRun(gate.mutex, gate.state, gate.inFlight);
    check(reject([&] { beginUnload(gate.mutex, gate.state, gate.inFlight); }) == "RUN_IN_PROGRESS",
          "admitted run blocks unload");
    releaseRun(gate.inFlight);
  }

  // 2. Unload moved the object to Unloading, then a run must be refused.
  {
    Gate gate;
    bool started = false;
    try {
      started = beginUnload(gate.mutex, gate.state, gate.inFlight);
    } catch (const TextException& error) {
      check(false, "clean unload must not throw");
    }
    check(started, "loaded object starts an unload");
    check(gate.state == Gate::State::Unloading, "state moved to Unloading");
    check(reject([&] { admitRun(gate.mutex, gate.state, gate.inFlight); }) == "UNLOAD_IN_FLIGHT",
          "a run cannot be admitted while unloading");
    finishUnload(gate.mutex, gate.state);
    check(gate.state == Gate::State::Idle, "finishUnload lands on Idle");
  }

  // 3. A finished run allows unload, and the object can be loaded again.
  {
    Gate gate;
    admitRun(gate.mutex, gate.state, gate.inFlight);
    releaseRun(gate.inFlight);
    check(beginUnload(gate.mutex, gate.state, gate.inFlight), "a finished run allows unload");
    finishUnload(gate.mutex, gate.state);
    {
      std::unique_lock lock(gate.mutex);
      gate.state = Gate::State::Loading;
      gate.state = Gate::State::Loaded;
    }
    admitRun(gate.mutex, gate.state, gate.inFlight);
    check(gate.inFlight.load() == 1, "the object accepts a run after a reload");
    releaseRun(gate.inFlight);
  }

  // 4. Race: exactly one side must win, and the loser must see the other's
  // state rather than a half-applied transition.
  for (int round = 0; round < 500; ++round) {
    Gate gate;
    gate.state = Gate::State::Loaded;
    gate.inFlight.store(0);
    bool admitted = false;
    bool unloading = false;
    std::string admitCode;
    std::string unloadCode;
    Rendezvous rendezvous;
    std::thread runner([&] {
      rendezvous.wait();
      admitCode = reject([&] { admitRun(gate.mutex, gate.state, gate.inFlight); });
      admitted = admitCode.empty();
    });
    std::thread unloader([&] {
      rendezvous.wait();
      bool started = false;
      unloadCode = reject([&] { started = beginUnload(gate.mutex, gate.state, gate.inFlight); });
      unloading = started;
    });
    rendezvous.release();
    runner.join();
    unloader.join();

    check(admitted != unloading, "exactly one of run/unload wins");
    if (admitted) {
      check(unloadCode == "RUN_IN_PROGRESS", "the losing unload reports the run");
      check(gate.inFlight.load() == 1, "the winning run holds the reservation");
      releaseRun(gate.inFlight);
    } else {
      check(admitCode == "UNLOAD_IN_FLIGHT", "the losing run reports the unload");
      check(gate.state == Gate::State::Unloading, "the winning unload owns the state");
    }
  }

  // 5. Once unload won, every concurrent admission is rejected, not queued.
  {
    Gate gate;
    check(beginUnload(gate.mutex, gate.state, gate.inFlight), "open the unload");
    std::atomic<int> rejected{0};
    std::thread workers[3];
    for (auto& worker : workers) {
      worker = std::thread([&] {
        if (reject([&] { admitRun(gate.mutex, gate.state, gate.inFlight); }) == "UNLOAD_IN_FLIGHT") {
          rejected.fetch_add(1);
        }
      });
    }
    for (auto& worker : workers) worker.join();
    check(rejected.load() == 3, "all concurrent runs are rejected during unload");
  }

  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("run_admission_test ok\n");
  return 0;
}
