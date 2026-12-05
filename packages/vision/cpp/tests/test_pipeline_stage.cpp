// ------------------------------------------------------------------------------
// Stage registry semantics. The interesting cases are the ones a handle gets
// wrong: resolving after the object is gone, resolving twice, and trusting an
// address that was reused.
// ------------------------------------------------------------------------------
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <variant>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"

using namespace nitro_onnx;
using namespace nitro_onnx::vision;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

class FakeStage final : public IPipelineStage {
 public:
  core::NativeStatus run(const std::shared_ptr<NativeImage>&,
                         const std::shared_ptr<margelo::nitro::AnyMap>&,
                         IPayloadSink*) override {
    ++calls;
    return std::monostate{};
  }

  int calls = 0;
};

}  // namespace

int main() {
  const std::size_t baseline = liveStageCount();

  // ---- one object keeps one handle ----------------------------------------
  {
    auto stage = std::make_shared<FakeStage>();
    const std::uint64_t first = stageHandleOf(stage);
    const std::uint64_t second = stageHandleOf(stage);
    check(first != 0, "a live stage gets a non-zero handle");
    check(first == second, "asking twice returns the same handle");
    check(resolveStage(first) == stage, "the handle resolves back to the object");
    check(liveStageCount() == baseline + 1, "one entry after registration");

    const std::uint64_t released = first;
    releaseStage(released);
    check(resolveStage(released) == nullptr, "a released handle no longer resolves");
    check(liveStageCount() == baseline, "the registry is back to baseline");
    // The registry only ever held a weak reference, so releasing it changes no
    // reference count: the caller's shared_ptr was the only owner all along.
    check(stage.use_count() == 1, "the registry never held a strong reference");
  }

  // ---- a dead object takes its handle with it ------------------------------
  std::uint64_t stale = 0;
  {
    auto stage = std::make_shared<FakeStage>();
    stale = stageHandleOf(stage);
    check(stale != 0, "stale entry registers");
  }
  check(resolveStage(stale) == nullptr, "a handle whose object died does not resolve");
  check(liveStageCount() == baseline, "and it is pruned without an explicit release");

  // ---- degenerate handles -------------------------------------------------
  check(stageHandleOf(nullptr) == 0, "a null stage has no handle");
  check(resolveStage(0) == nullptr, "handle 0 never resolves");
  check(resolveStage(999999) == nullptr, "an unknown handle never resolves");
  releaseStage(0);
  releaseStage(999999);
  check(liveStageCount() == baseline, "degenerate calls do not grow the registry");

  // ---- two stages are distinct --------------------------------------------
  {
    auto a = std::make_shared<FakeStage>();
    auto b = std::make_shared<FakeStage>();
    const std::uint64_t ha = stageHandleOf(a);
    const std::uint64_t hb = stageHandleOf(b);
    check(ha != 0 && hb != 0, "both register");
    check(ha != hb, "distinct objects get distinct handles");
    check(resolveStage(ha) == a, "handle a resolves to a");
    check(resolveStage(hb) == b, "handle b resolves to b");

    // Driving a resolved stage through the interface is the actual contract:
    // the caller holds a handle, not a hybrid pointer.
    auto resolved = resolveStage(ha);
    core::NativeStatus status = resolved->run(nullptr, nullptr);
    check(std::get_if<core::NativeError>(&status) == nullptr, "the fake accepts a null frame");
    check(a->calls == 1, "run reached the resolved object");

    releaseStage(ha);
    releaseStage(hb);
    check(liveStageCount() == baseline, "both released");
  }

  if (failures == 0) {
    std::printf("stage registry: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "stage registry: %d failures\n", failures);
  return 1;
}
