#include "nitro_onnx/vision_camera/js_stage.hpp"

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

// Bumped by cancelPendingJsStages. A run compares its snapshot against this to
// tell "not done yet" from "the frame was abandoned".
std::atomic<std::uint64_t> pendingEpoch{0};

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
    auto slot = std::make_shared<JsSlot>();
    const std::uint64_t epoch = pendingEpoch.load(std::memory_order_acquire);

    const JsStageDone done = [slot](const std::shared_ptr<margelo::nitro::AnyMap>& next) {
      {
        std::lock_guard<std::mutex> lock(slot->mutex);
        if (slot->ready) return;
        slot->ready = true;
        slot->result = next;
      }
      slot->cv.notify_all();
    };

    try {
      fn_(context, done);
    } catch (const std::exception& error) {
      return core::NativeError{core::Error::Code::InternalError,
                               std::string("js stage dispatch failed: ") + error.what()};
    } catch (...) {
      return core::NativeError{core::Error::Code::InternalError,
                               "js stage dispatch failed"};
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeoutNs_);
    std::shared_ptr<margelo::nitro::AnyMap> next;
    bool timedOut = false;
    {
      std::unique_lock<std::mutex> lock(slot->mutex);
      while (!slot->ready) {
        if (pendingEpoch.load(std::memory_order_acquire) != epoch) {
          // Mark ready so a later done() is a no-op, then leave without its result.
          slot->ready = true;
          return core::NativeError{core::Error::Code::Cancelled, "js stage cancelled"};
        }
        if (slot->cv.wait_until(lock, std::min(deadline, std::chrono::steady_clock::now() +
                                                             kCancelPollSlice),
                                [&] { return slot->ready; })) {
          break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
          slot->ready = true;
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
  JsStageFunction fn_;
  std::uint64_t timeoutNs_;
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

void cancelPendingJsStages() { pendingEpoch.fetch_add(1, std::memory_order_acq_rel); }

}  // namespace nitro_onnx::vision_camera
