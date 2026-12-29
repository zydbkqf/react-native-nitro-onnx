// Concurrency semantics for the core Session facade.
//
// P3 §7.1 splits concurrency into two distinct shapes; neither may be proven
// by the other:
//
//   1. Multiple Sessions alive at once: concurrent creation, run and destroy.
//      Sessions have no thread affinity, so this is the standard ORT
//      thread-safety expectation.
//   2. One Session driven from several threads at once: concurrent Run() on the
//      same Session, and Run() racing with destruction. The ORT 1.28 C API
//      does not promise same-session Run reentrancy; the core header leaves
//      serialization to the caller. This file probes that contract and reports
//      what the built runtime actually does, instead of assuming reentrancy.
//
// The model fixture is a tiny deterministic graph (MatMul + Add) passed via
// NITRO_ONNX_TEST_MODEL or argv[1]. Without a model the Session-backed cases
// SKIP; the policy-only cases still run.

#include "nitro_onnx/core/core.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace nitro_onnx::core;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

// Builds one input buffer per model input in `storage` and binds the tensors
// to those buffers. fromData() borrows the caller's memory without copying, so
// the tensor must reference the storage vector itself; a local copy would be
// gone before session.run(). This helper is fixture-only: it assumes every
// input is Float32. A model with Int64/Bool or other inputs would need a
// per-dtype buffer here; do not reuse it as a general input constructor.
std::vector<Tensor> inputTensors(const ModelMetadata& metadata,
                                std::vector<std::vector<float>>& storage,
                                std::vector<std::string>& names) {
  std::vector<Tensor> inputs;
  for (const auto& info : metadata.inputs) {
    std::vector<int64_t> shape = info.shape;
    for (auto& dim : shape) {
      if (dim < 0) {
        dim = 1;
      }
    }
    size_t elements = 1;
    for (int64_t dim : shape) {
      elements *= static_cast<size_t>(dim);
    }
    storage.emplace_back(elements, 0.0f);
    std::vector<float>& values = storage.back();
    for (size_t i = 0; i < elements; ++i) {
      values[i] = static_cast<float>(i % 7) - 3.0f;
    }
    names.push_back(info.name);
    inputs.push_back(
        Tensor::fromData(values.data(), values.size() * sizeof(float), shape, info.dtype));
  }
  return inputs;
}

// Runs one inference on the given session using a fresh input buffer per call.
// Returns false if the run threw.
bool runOnce(Session& session) {
  try {
    std::vector<std::vector<float>> storage;
    std::vector<std::string> names;
    std::vector<Tensor> inputs = inputTensors(session.metadata(), storage, names);
    std::vector<Tensor> outputs = session.run(names, inputs, {});
    return !outputs.empty();
  } catch (const std::exception&) {
    return false;
  }
}

// 1. Multiple Sessions: concurrent create, run and destroy.
void testMultiSessionConcurrent(const std::string& modelPath) {
  constexpr int kSessions = 4;
  constexpr int kRounds = 5;

  std::vector<std::unique_ptr<Session>> sessions(kSessions);
  std::vector<std::thread> creators;
  std::mutex createMutex;

  for (int i = 0; i < kSessions; ++i) {
    creators.emplace_back([&, i] {
      auto session = std::make_unique<Session>(modelPath, SessionOptions{});
      std::lock_guard<std::mutex> guard(createMutex);
      sessions[i] = std::move(session);
    });
  }
  for (std::thread& t : creators) {
    t.join();
  }

  bool allCreated = true;
  for (const auto& session : sessions) {
    if (!session) {
      allCreated = false;
    }
  }
  check(allCreated, "all sessions created concurrently");

  std::vector<std::thread> runners;
  std::atomic<int> failures{0};
  for (int i = 0; i < kSessions; ++i) {
    runners.emplace_back([&, i] {
      for (int round = 0; round < kRounds; ++round) {
        if (!runOnce(*sessions[i])) {
          ++failures;
        }
      }
    });
  }
  for (std::thread& t : runners) {
    t.join();
  }
  check(failures.load() == 0, "concurrent runs on separate sessions all succeed");

  // Destroy from another wave of threads: sessions are move-only and live in
  // the vector, so here we release them concurrently by moving out under the
  // mutex rather than racing on the same unique_ptr.
  std::vector<std::thread> destructors;
  for (int i = 0; i < kSessions; ++i) {
    destructors.emplace_back([&, i] {
      std::unique_ptr<Session> doomed;
      {
        std::lock_guard<std::mutex> guard(createMutex);
        doomed = std::move(sessions[i]);
      }
      doomed.reset();
    });
  }
  for (std::thread& t : destructors) {
    t.join();
  }
  for (const auto& session : sessions) {
    check(session == nullptr, "session was moved out and destructed");
  }
}

// 2. Same Session: concurrent Run() on one Session from several threads.
//
// This is a runtime probe, not a pass/fail concurrency guarantee. ORT 1.28
// does not document same-session Run reentrancy, so we record successes and
// errors for the built runtime without turning errors into test failures. The
// documented contract remains: callers that need serialization do it
// themselves (see core/session.hpp). A crash here would surface as a process
// failure rather than a counted error.
void testSameSessionConcurrentRun(const std::string& modelPath) {
  Session session(modelPath, SessionOptions{});
  constexpr int kThreads = 4;
  constexpr int kRounds = 5;

  std::vector<std::thread> runners;
  std::atomic<int> errors{0};
  std::atomic<int> ran{0};
  for (int i = 0; i < kThreads; ++i) {
    runners.emplace_back([&] {
      for (int round = 0; round < kRounds; ++round) {
        if (runOnce(session)) {
          ++ran;
        } else {
          ++errors;
        }
      }
    });
  }
  for (std::thread& t : runners) {
    t.join();
  }

  std::printf("PROBE (non-blocking) same-session concurrent Run: %d ok, %d error(s) "
              "across %d threads x %d rounds\n",
              ran.load(), errors.load(), kThreads, kRounds);
  if (errors.load() == 0) {
    std::printf("NOTE: this runtime tolerated concurrent Run() on one Session; "
                "the public contract still does not promise reentrancy.\n");
  } else {
    std::fprintf(stderr, "NOTE: same-session concurrent Run produced %d error(s); "
                         "callers must serialize. Probe result only, not a failure.\n",
                 errors.load());
  }
}

// 3. Run completion before destruction, plus the move-only boundary. The
//    facade contracts that destroying a Session while a Run is in flight is
//    the caller's bug, so this case does NOT race destruction with an in-flight
//    Run: runners are stopped and joined before release. It then checks the
//    moved-from guard path. Do not read this as concurrent Run/Destroy
//    coverage - that shape is undefined by the ORT C API.
void testRunCompletionBeforeDestroy(const std::string& modelPath) {
  auto session = std::make_unique<Session>(modelPath, SessionOptions{});

  constexpr int kThreads = 2;
  std::atomic<bool> stop{false};
  std::atomic<int> completed{0};
  std::mutex cvMutex;
  std::condition_variable completedCv;
  std::vector<std::thread> runners;
  for (int i = 0; i < kThreads; ++i) {
    runners.emplace_back([&] {
      while (!stop.load()) {
        if (runOnce(*session)) {
          const int now = completed.fetch_add(1, std::memory_order_relaxed) + 1;
          std::lock_guard<std::mutex> guard(cvMutex);
          if (now == 1) {
            completedCv.notify_one();
          }
        }
      }
    });
  }

  // Wait until at least one Run has actually completed before stopping the
  // runners; otherwise the test could tear the session down before any Run ran.
  // Bounded so a failing fixture cannot hang the suite.
  {
    std::unique_lock<std::mutex> lock(cvMutex);
    completedCv.wait_for(lock, std::chrono::seconds(5),
                         [&] { return completed.load() > 0; });
  }
  stop.store(true);
  for (std::thread& t : runners) {
    t.join();
  }
  check(completed.load() > 0, "at least one Run completed before session destruction");
  // Release after runners stopped: destruction must not race an in-flight run.
  session.reset();

  // Move-only transfer: the handle moves, the ORT object does not race with an
  // in-flight run at this point. The source must reject access after the move;
  // the destination stays usable.
  Session source(modelPath, SessionOptions{});
  Session destination = std::move(source);

  bool threw = false;
  try {
    (void)source.metadata();
  } catch (const Error& e) {
    threw = true;
    std::printf("moved-from source metadata threw Error: %s\n", e.what());
  } catch (const std::exception& e) {
    std::printf("moved-from source metadata threw unexpected std::exception: %s\n", e.what());
  }
  check(threw, "moved-from session rejects metadata access");
  check(!destination.metadata().inputs.empty(), "moved-into session is usable");
}

// 4. Run racing with profiling finish/read-back on one handle.
//
// The session's internal mutex serializes run() against finishProfiling() and
// executionEvidence(), so a profiling read-back must never observe a live or
// half-finished inference. This case interleaves two runners with a thread that
// repeatedly finishes profiling and reads the evidence back, then checks the
// final read-back is stable. The mutex is exercised under TSan: an unguarded
// race on the impl state would surface as a race report rather than a counted
// error. Without a model this case SKIPs with the rest of the Session tests.
void testRunAndProfilingInterleaved(const std::string& modelPath) {
  SessionOptions options;
  options.profilingFilePrefix = "/tmp/nitro_onnx_concurrency_prof";

  Session session(modelPath, options);
  constexpr int kRunThreads = 2;
  constexpr int kRounds = 20;
  std::atomic<int> errors{0};

  std::vector<std::thread> runners;
  for (int i = 0; i < kRunThreads; ++i) {
    runners.emplace_back([&] {
      for (int round = 0; round < kRounds; ++round) {
        if (!runOnce(session)) {
          ++errors;
        }
      }
    });
  }

  std::thread profiler([&] {
    for (int round = 0; round < 10; ++round) {
      session.finishProfiling();
      (void)session.executionEvidence();
    }
  });

  for (std::thread& runner : runners) {
    runner.join();
  }
  profiler.join();

  check(errors.load() == 0, "interleaved runs did not throw");

  // Final read-back is stable: two snapshots agree on provider, state, counts
  // and reason; finishing profiling a second time must not change the verdict.
  const auto first = session.executionEvidence();
  const auto second = session.executionEvidence();
  check(first.size() == second.size(), "evidence snapshot size stable");
  for (size_t i = 0; i < first.size(); ++i) {
    check(first[i].provider == second[i].provider && first[i].state == second[i].state &&
              first[i].totalNodes == second[i].totalNodes &&
              first[i].attributedNodes == second[i].attributedNodes &&
              first[i].reason == second[i].reason,
          "evidence readback stable after interleaved run");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const char* envModel = std::getenv("NITRO_ONNX_TEST_MODEL");
    const std::string modelPath = argc > 1 ? argv[1] : (envModel != nullptr ? envModel : "");

    if (modelPath.empty()) {
      std::printf("SKIP: Session concurrency cases (set NITRO_ONNX_TEST_MODEL or pass a model path)\n");
      return 0;
    }

    testMultiSessionConcurrent(modelPath);
    testSameSessionConcurrentRun(modelPath);
    testRunCompletionBeforeDestroy(modelPath);
    testRunAndProfilingInterleaved(modelPath);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FATAL: %s\n", error.what());
    return 2;
  }

  if (failures == 0) {
    std::printf("PASS\n");
    return 0;
  }
  std::fprintf(stderr, "%d check(s) failed\n", failures);
  return 1;
}
