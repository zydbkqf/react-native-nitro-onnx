#include "nitro_onnx/vision_camera/js_stage.hpp"
#include "nitro_onnx/vision_camera/run_cancellation.hpp"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>

#include <NitroModules/AnyMap.hpp>

namespace vc = nitro_onnx::vision_camera;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::printf("FAIL %s\n", what.c_str());
    ++failures;
  }
}

std::shared_ptr<margelo::nitro::AnyMap> makeMap(double value) {
  auto map = margelo::nitro::AnyMap::make();
  map->setAny("value", value);
  return map;
}

double valueOf(const std::shared_ptr<margelo::nitro::AnyMap>& map) {
  return map->getDouble("value");
}

// A completed frame: the map `done` receives becomes the frame context.
void completes() {
  const auto handle = vc::registerJsStage(
      [](const std::shared_ptr<margelo::nitro::AnyMap>&, const vc::JsStageDone& done) {
        done(makeMap(7));
      },
      20);
  check(handle >= vc::kJsStageHandleBase, "handle is in the JS range");
  check(vc::resolveJsStage(handle) != nullptr, "registered stage resolves");

  auto stage = vc::resolveJsStage(handle);
  auto context = makeMap(1);
  context->setAny("keep", "native");
  const auto status = stage->run(nullptr, context, nullptr);
  check(std::holds_alternative<std::monostate>(status), "run succeeds");
  check(valueOf(context) == 7, "context replaced by the JS map");
  check(!context->contains("keep"), "keys dropped by the JS map disappear");

  // `done(undefined)` keeps the frame context untouched.
  const auto untouched = vc::registerJsStage(
      [](const std::shared_ptr<margelo::nitro::AnyMap>&, const vc::JsStageDone& done) {
        done(nullptr);
      },
      20);
  auto context2 = makeMap(3);
  const auto status2 = vc::resolveJsStage(untouched)->run(nullptr, context2, nullptr);
  check(std::holds_alternative<std::monostate>(status2), "undefined result succeeds");
  check(valueOf(context2) == 3, "undefined result keeps the context");

  vc::releaseJsStage(handle);
  vc::releaseJsStage(untouched);
  check(vc::resolveJsStage(handle) == nullptr, "released handle stops resolving");
}

// A function that never answers fails the frame instead of stalling it.
void timesOut() {
  const auto handle = vc::registerJsStage(
      [](const std::shared_ptr<margelo::nitro::AnyMap>&, const vc::JsStageDone&) {
        // Deliberately no done(): the frame must time out.
      },
      5);
  auto context = makeMap(1);
  const auto started = std::chrono::steady_clock::now();
  const auto status = vc::resolveJsStage(handle)->run(nullptr, context, nullptr);
  const auto elapsed = std::chrono::steady_clock::now() - started;
  const auto* error = std::get_if<nitro_onnx::core::NativeError>(&status);
  check(error != nullptr && error->code == nitro_onnx::core::Error::Code::Timeout, "times out");
  check(elapsed >= std::chrono::milliseconds(3), "waited for the timeout");
  check(valueOf(context) == 1, "timed-out context is unchanged");
  vc::releaseJsStage(handle);
}

// This camera's stop() withdraws the frame: the wait ends at once, not at the deadline.
void cancels() {
  const auto handle = vc::registerJsStage(
      [](const std::shared_ptr<margelo::nitro::AnyMap>&, const vc::JsStageDone& done) {
        // Answers late, like a JS function still sitting in its own queue.
        std::thread([done] {
          std::this_thread::sleep_for(std::chrono::milliseconds(60));
          done(makeMap(9));
        }).detach();
      },
      500);

  vc::RunCancellation camera;
  std::atomic<bool> cancelled{false};
  std::thread runner([&] {
    vc::RunGuard guard(&camera);
    const auto status = vc::resolveJsStage(handle)->run(nullptr, makeMap(1), nullptr);
    const auto* error = std::get_if<nitro_onnx::core::NativeError>(&status);
    cancelled = error != nullptr && error->code == nitro_onnx::core::Error::Code::Cancelled;
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  const auto started = std::chrono::steady_clock::now();
  camera.cancel();
  runner.join();
  const auto elapsed = std::chrono::steady_clock::now() - started;
  check(cancelled, "cancel reports Cancelled");
  check(elapsed < std::chrono::milliseconds(100), "cancel does not wait for the timeout");
  vc::releaseJsStage(handle);
}

// stop() during an earlier native stage has to reach the JS stage after it: the
// frame's generation is frozen at start, not read when the stage happens to run.
void stopBeforeTheJsStageStillCancelsTheFrame() {
  std::atomic<int> dispatched{0};
  const auto handle = vc::registerJsStage(
      [&dispatched](const std::shared_ptr<margelo::nitro::AnyMap>&, const vc::JsStageDone& done) {
        dispatched.fetch_add(1, std::memory_order_relaxed);
        done(makeMap(7));
      },
      100);

  vc::RunCancellation camera;
  vc::RunGuard guard(&camera);
  // Stands in for the detector that was running when the user stopped.
  camera.cancel();
  const auto status = vc::resolveJsStage(handle)->run(nullptr, makeMap(1), nullptr);
  const auto* error = std::get_if<nitro_onnx::core::NativeError>(&status);
  check(error != nullptr && error->code == nitro_onnx::core::Error::Code::Cancelled,
        "a stop before the stage still cancels it");
  check(dispatched.load() == 0, "the cancelled stage never reached the JS runtime");
  vc::releaseJsStage(handle);
}

// Another camera's stop() must not withdraw this frame.
void cancellationIsPerCamera() {
  const auto handle = vc::registerJsStage(
      [](const std::shared_ptr<margelo::nitro::AnyMap>&, const vc::JsStageDone& done) {
        done(makeMap(4));
      },
      100);
  vc::RunCancellation other;
  auto context = makeMap(1);
  std::atomic<bool> cancelled{false};
  std::thread runner([&] {
    vc::RunGuard guard(&other);
    const auto status = vc::resolveJsStage(handle)->run(nullptr, context, nullptr);
    const auto* error = std::get_if<nitro_onnx::core::NativeError>(&status);
    cancelled = error != nullptr && error->code == nitro_onnx::core::Error::Code::Cancelled;
  });
  runner.join();
  check(!cancelled, "a frame completes under a generation nobody bumped");
  check(valueOf(context) == 4, "the frame kept its result");

  // Bumping the generation the frame runs under is what cancels it.
  const auto slow = vc::registerJsStage(
      [](const std::shared_ptr<margelo::nitro::AnyMap>&, const vc::JsStageDone&) {}, 80);
  std::atomic<bool> cancelledSlow{false};
  std::thread slowRunner([&] {
    vc::RunGuard guard(&other);
    const auto status = vc::resolveJsStage(slow)->run(nullptr, makeMap(1), nullptr);
    const auto* error = std::get_if<nitro_onnx::core::NativeError>(&status);
    cancelledSlow = error != nullptr && error->code == nitro_onnx::core::Error::Code::Cancelled;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  other.cancel();
  slowRunner.join();
  check(cancelledSlow, "the same generation cancels its own frame");

  vc::releaseJsStage(handle);
  vc::releaseJsStage(slow);
}

// A timed-out callback is still queued: the next frame must not queue another.
void callbackQueueIsBounded() {
  std::atomic<int> dispatched{0};
  const auto handle = vc::registerJsStage(
      [&dispatched](const std::shared_ptr<margelo::nitro::AnyMap>&, const vc::JsStageDone&) {
        dispatched.fetch_add(1, std::memory_order_relaxed);
        // Deliberately no done(): the callback never returns.
      },
      5);
  auto stage = vc::resolveJsStage(handle);

  const auto first = stage->run(nullptr, makeMap(1), nullptr);
  const auto* firstError = std::get_if<nitro_onnx::core::NativeError>(&first);
  check(firstError != nullptr && firstError->code == nitro_onnx::core::Error::Code::Timeout,
        "the first frame times out");
  check(dispatched.load() == 1, "the first frame was dispatched");

  const auto started = std::chrono::steady_clock::now();
  const auto second = stage->run(nullptr, makeMap(2), nullptr);
  const auto elapsed = std::chrono::steady_clock::now() - started;
  const auto* secondError = std::get_if<nitro_onnx::core::NativeError>(&second);
  check(secondError != nullptr && secondError->code == nitro_onnx::core::Error::Code::Timeout,
        "a frame behind an outstanding callback fails");
  check(dispatched.load() == 1, "no second dispatch while one is outstanding");
  check(elapsed < std::chrono::milliseconds(5), "the busy frame fails without waiting");
  vc::releaseJsStage(handle);
}

void registryCounts() {
  const std::size_t before = vc::liveJsStageCount();
  auto handle = vc::registerJsStage(
      [](const std::shared_ptr<margelo::nitro::AnyMap>&, const vc::JsStageDone&) {}, 0);
  check(vc::liveJsStageCount() == before + 1, "register increments the count");
  vc::releaseJsStage(handle);
  check(vc::liveJsStageCount() == before, "release decrements the count");
  check(vc::resolveJsStage(0) == nullptr, "handle 0 does not resolve");
}

}  // namespace

int main() {
  completes();
  timesOut();
  cancels();
  stopBeforeTheJsStageStillCancelsTheFrame();
  cancellationIsPerCamera();
  callbackQueueIsBounded();
  registryCounts();
  if (failures == 0) {
    std::printf("js_stage: all checks passed\n");
    return 0;
  }
  std::printf("js_stage: %d failure(s)\n", failures);
  return 1;
}
