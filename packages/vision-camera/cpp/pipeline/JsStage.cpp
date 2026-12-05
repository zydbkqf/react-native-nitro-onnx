#include "nitro_onnx/vision_camera/js_stage.hpp"

#include "nitro_onnx/vision_camera/run_cancellation.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#include <NitroModules/AnyMap.hpp>

namespace nitro_onnx::vision_camera {
namespace {

constexpr double kDefaultTimeoutMs = 100.0;
constexpr double kMinTimeoutMs = 1.0;
constexpr double kMaxTimeoutMs = 5000.0;
// Cancellation is polled instead of tracked in a set of waiting slots: one
// comparison per slice, and no lifetime problems with a slot that already
// returned while the canceller iterates its list.
constexpr auto kCancelPollSlice = std::chrono::milliseconds(5);

std::uint64_t defaultTimeoutNs(double timeoutMs) {
  const double clamped =
      std::clamp(timeoutMs > 0 ? timeoutMs : kDefaultTimeoutMs, kMinTimeoutMs, kMaxTimeoutMs);
  return static_cast<std::uint64_t>(clamped * 1'000'000.0);
}

struct JsSlot;

// One outstanding dispatch per stage. A timeout does not free it: the callback is
// still queued in the JS runtime, and clearing the flag would let the next frame
// queue another one behind a runtime that is already behind. Only the callback's
// own completion frees it, so the queue depth stays bounded at one.
struct JsDoor {
  std::mutex mutex;
  std::shared_ptr<JsSlot> active;
};

// One frame's handoff. `done` may arrive after `run` returned (timeout or cancel
// already fired); the slot then only stores a value nobody reads.
struct JsSlot {
  std::mutex mutex;
  std::condition_variable cv;
  bool ready = false;
  std::shared_ptr<margelo::nitro::AnyMap> result;
};

class JsStage final : public vision::IPipelineStage {
 public:
  JsStage(JsStageFunction fn, std::uint64_t timeoutNs)
      : fn_(std::move(fn)), timeoutNs_(timeoutNs) {}

  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>& /* image */,
                         const std::shared_ptr<margelo::nitro::AnyMap>& context,
                         vision::IPayloadSink* /* sink */) override {
    // No pixels: the JS function only sees the context map. That is what keeps
    // ImageProxy/PixelBuffer lifetimes out of the JS thread entirely.
    // The cancellation is the camera's own: another camera stopping must not
    // cancel this frame. The generation comes from the frame's RunGuard, not
    // from the live counter, so a stop() that landed while an earlier native
    // stage was working still cancels this stage. Null outside a run, which is
    // a plain unit-test call.
    const RunCancellation* run = currentRun();
    const std::uint64_t generation = currentRunGeneration();
    if (run != nullptr && run->generation() != generation) {
      // stop() landed while an earlier stage was working. Nothing was dispatched
      // yet, so the door is free and the JS runtime sees no useless call.
      return core::NativeError{core::Error::Code::Cancelled, "js stage cancelled"};
    }

    auto slot = std::make_shared<JsSlot>();
    const std::shared_ptr<JsDoor> door = door_;
    {
      std::lock_guard<std::mutex> lock(door->mutex);
      if (door->active != nullptr) {
        return core::NativeError{core::Error::Code::Timeout,
                                 "js stage busy: the previous callback has not returned"};
      }
      door->active = slot;
    }

    const JsStageDone done = [slot, door](const std::shared_ptr<margelo::nitro::AnyMap>& next) {
      {
        std::lock_guard<std::mutex> lock(slot->mutex);
        if (slot->ready) return;
        slot->ready = true;
        slot->result = next;
      }
      slot->cv.notify_all();
      // The frame this belonged to may already have given up; freeing the door
      // is still this callback's job, and the only place that does it.
      {
        std::lock_guard<std::mutex> lock(door->mutex);
        if (door->active == slot) door->active.reset();
      }
    };

    try {
      fn_(context, done);
    } catch (const std::exception& error) {
      releaseDoor(door, slot);
      return core::NativeError{core::Error::Code::InternalError,
                               std::string("js stage dispatch failed: ") + error.what()};
    } catch (...) {
      releaseDoor(door, slot);
      return core::NativeError{core::Error::Code::InternalError,
                               "js stage dispatch failed"};
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeoutNs_);
    std::shared_ptr<margelo::nitro::AnyMap> next;
    bool timedOut = false;
    {
      std::unique_lock<std::mutex> lock(slot->mutex);
      while (!slot->ready) {
        if (run != nullptr && run->generation() != generation) {
          // Leave without the result. The door stays taken until the callback
          // returns, because the callback is still sitting in the JS queue.
          return core::NativeError{core::Error::Code::Cancelled, "js stage cancelled"};
        }
        if (slot->cv.wait_until(lock, std::min(deadline, std::chrono::steady_clock::now() +
                                                             kCancelPollSlice),
                                [&] { return slot->ready; })) {
          break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
          timedOut = true;
          break;
        }
      }
      next = slot->result;
    }

    if (timedOut) {
      return core::NativeError{core::Error::Code::Timeout,
                               "js stage did not call done before the timeout"};
    }
    if (next == nullptr) {
      // `done(undefined)` is legal: the frame keeps the context it had.
      return std::monostate{};
    }

    // Per-frame map, replaced as a whole: keys a function dropped disappear,
    // and a key it added is what the next native stage reads.
    context->clear();
    for (const auto& key : next->getAllKeys()) {
      context->setAny(key, next->getAny(key));
    }
    return std::monostate{};
  }

 private:
  // A dispatch that never reached the JS runtime (fn threw) is not outstanding.
  static void releaseDoor(const std::shared_ptr<JsDoor>& door,
                          const std::shared_ptr<JsSlot>& slot) noexcept {
    std::lock_guard<std::mutex> lock(door->mutex);
    if (door->active == slot) door->active.reset();
  }

  JsStageFunction fn_;
  std::uint64_t timeoutNs_;
  std::shared_ptr<JsDoor> door_ = std::make_shared<JsDoor>();
};

std::mutex registryMutex;
std::map<std::uint64_t, std::shared_ptr<JsStage>> registry;
std::uint64_t nextHandle = kJsStageHandleBase;

}  // namespace

std::uint64_t registerJsStage(JsStageFunction fn, double timeoutMs) {
  if (!fn) return 0;
  auto stage = std::make_shared<JsStage>(std::move(fn), defaultTimeoutNs(timeoutMs));
  std::lock_guard<std::mutex> lock(registryMutex);
  const std::uint64_t handle = nextHandle++;
  registry.emplace(handle, std::move(stage));
  return handle;
}

void releaseJsStage(std::uint64_t handle) {
  std::lock_guard<std::mutex> lock(registryMutex);
  registry.erase(handle);
}

std::shared_ptr<vision::IPipelineStage> resolveJsStage(std::uint64_t handle) {
  if (handle < kJsStageHandleBase) return nullptr;
  std::lock_guard<std::mutex> lock(registryMutex);
  const auto it = registry.find(handle);
  return it == registry.end() ? nullptr : it->second;
}

std::size_t liveJsStageCount() {
  std::lock_guard<std::mutex> lock(registryMutex);
  return registry.size();
}

}  // namespace nitro_onnx::vision_camera
