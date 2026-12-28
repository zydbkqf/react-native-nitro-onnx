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
  return 0;
}
