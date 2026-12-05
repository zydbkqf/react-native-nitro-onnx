#include "nitro_onnx/vision_camera/js_stage.hpp"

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

// stop()/release() withdraws the frame: the wait ends at once, not at the deadline.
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

  std::atomic<bool> cancelled{false};
  std::thread runner([&] {
    const auto status = vc::resolveJsStage(handle)->run(nullptr, makeMap(1), nullptr);
    const auto* error = std::get_if<nitro_onnx::core::NativeError>(&status);
    cancelled = error != nullptr && error->code == nitro_onnx::core::Error::Code::Cancelled;
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  const auto started = std::chrono::steady_clock::now();
  vc::cancelPendingJsStages();
  runner.join();
  const auto elapsed = std::chrono::steady_clock::now() - started;
  check(cancelled, "cancel reports Cancelled");
  check(elapsed < std::chrono::milliseconds(100), "cancel does not wait for the timeout");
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
  registryCounts();
  if (failures == 0) {
    std::printf("js_stage: all checks passed\n");
    return 0;
  }
  std::printf("js_stage: %d failure(s)\n", failures);
  return 1;
}
