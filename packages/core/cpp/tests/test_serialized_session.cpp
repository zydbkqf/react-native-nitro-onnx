#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

#include "nitro_onnx/session/serialized_session.hpp"

namespace {

class ProbeSession final : public nitro_onnx::session::NativeSession {
 public:
  const char* apiVersion() const noexcept override { return "probe"; }
  const std::vector<nitro_onnx::core::TensorInfo>& inputs() const override { return inputs_; }
  const std::vector<nitro_onnx::core::TensorInfo>& outputs() const override { return outputs_; }

  std::vector<std::string> activeProviders() const override {
    return {"CPUExecutionProvider", "CoreMLExecutionProvider"};
  }

  void finishProfiling() override {}

  std::vector<nitro_onnx::core::ExecutionEvidence> executionEvidence() const override {
    return {};
  }

  nitro_onnx::core::NativeResult<std::vector<nitro_onnx::core::Tensor>> run(
      const std::vector<std::string>&, const std::vector<nitro_onnx::core::TensorView>&,
      const std::vector<std::string>&) const override {
    const int now = inFlight_.fetch_add(1) + 1;
    int seen = peak_.load();
    while (now > seen && !peak_.compare_exchange_weak(seen, now)) {
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    inFlight_.fetch_sub(1);
    return std::vector<nitro_onnx::core::Tensor>{};
  }

  int peak() const { return peak_.load(); }

 private:
  std::vector<nitro_onnx::core::TensorInfo> inputs_;
  std::vector<nitro_onnx::core::TensorInfo> outputs_;
  mutable std::atomic<int> inFlight_{0};
  mutable std::atomic<int> peak_{0};
};

// Records whether a profiling call ever entered while a run was still in flight.
class InterleaveProbe final : public nitro_onnx::session::NativeSession {
 public:
  const char* apiVersion() const noexcept override { return "interleave"; }
  const std::vector<nitro_onnx::core::TensorInfo>& inputs() const override { return inputs_; }
  const std::vector<nitro_onnx::core::TensorInfo>& outputs() const override { return outputs_; }

  std::vector<std::string> activeProviders() const override { return {}; }

  void finishProfiling() override {
    noteProfilingCall();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  std::vector<nitro_onnx::core::ExecutionEvidence> executionEvidence() const override {
    noteProfilingCall();
    return {};
  }

  nitro_onnx::core::NativeResult<std::vector<nitro_onnx::core::Tensor>> run(
      const std::vector<std::string>&, const std::vector<nitro_onnx::core::TensorView>&,
      const std::vector<std::string>&) const override {
    const int now = runInFlight_.fetch_add(1) + 1;
    int seen = peakRun_.load();
    while (now > seen && !peakRun_.compare_exchange_weak(seen, now)) {
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    runInFlight_.fetch_sub(1);
    return std::vector<nitro_onnx::core::Tensor>{};
  }

  int peakRun() const { return peakRun_.load(); }
  int profilingRaces() const { return profilingRaces_.load(); }

 private:
  void noteProfilingCall() const {
    if (runInFlight_.load() != 0) {
      profilingRaces_.fetch_add(1);
    }
  }

  std::vector<nitro_onnx::core::TensorInfo> inputs_;
  std::vector<nitro_onnx::core::TensorInfo> outputs_;
  mutable std::atomic<int> runInFlight_{0};
  mutable std::atomic<int> peakRun_{0};
  mutable std::atomic<int> profilingRaces_{0};
};

}  // namespace

int main() {
  auto probe = std::make_shared<ProbeSession>();
  auto session = nitro_onnx::session::serializedSession(probe);
  std::vector<std::thread> workers;
  for (int i = 0; i < 4; ++i) {
    workers.emplace_back([session]() { session->run({}, {}, {}); });
  }
  for (std::thread& worker : workers) {
    worker.join();
  }
  if (probe->peak() != 1) {
    std::printf("FAIL: peak in-flight runs was %d, expected 1\n", probe->peak());
    return 1;
  }
  std::printf("OK: serialized session peak in-flight 1\n");

  const auto active = session->activeProviders();
  if (active.size() != 2 || active[0] != "CPUExecutionProvider" ||
      active[1] != "CoreMLExecutionProvider") {
    std::printf("FAIL: activeProviders not forwarded through serialized wrapper\n");
    return 1;
  }
  std::printf("OK: serialized wrapper forwards activeProviders\n");

  // run() must be mutually exclusive with finishProfiling() and
  // executionEvidence(): a profiling read-back must not enter while an
  // inference is in flight. The probe sleeps inside run() to open a deterministic
  // window, so an unlocked wrapper would surface as either a peak above 1 or a
  // profiling call that observed a live run.
  auto interleave = std::make_shared<InterleaveProbe>();
  auto interleaved = nitro_onnx::session::serializedSession(interleave);
  std::vector<std::thread> interleavedWorkers;
  for (int i = 0; i < 4; ++i) {
    interleavedWorkers.emplace_back([interleaved]() {
      for (int round = 0; round < 8; ++round) {
        interleaved->run({}, {}, {});
      }
    });
  }
  for (int i = 0; i < 2; ++i) {
    interleavedWorkers.emplace_back([interleaved]() {
      for (int round = 0; round < 16; ++round) {
        interleaved->finishProfiling();
        (void)interleaved->executionEvidence();
        (void)interleaved->finishProfilingAndGetEvidence();
      }
    });
  }
  for (std::thread& worker : interleavedWorkers) {
    worker.join();
  }
  if (interleave->peakRun() != 1) {
    std::printf("FAIL: peak concurrent runs was %d, expected 1\n", interleave->peakRun());
    return 1;
  }
  if (interleave->profilingRaces() != 0) {
    std::printf("FAIL: profiling read-back raced with a live run %d time(s)\n",
                interleave->profilingRaces());
    return 1;
  }
  std::printf("OK: profiling finish/evidence is serialized against run\n");
  return 0;
}
