#include "nitro_onnx/vision/pipeline_stage.hpp"

#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace nitro_onnx::vision {
namespace {

struct Registry {
  std::mutex mutex;
  std::uint64_t next = 1;
  std::unordered_map<std::uint64_t, std::weak_ptr<IPipelineStage>> byHandle;
  // Reverse lookup so a stage that asks twice keeps one handle. Keyed by raw
  // pointer, validated against the weak_ptr before it is trusted: an address
  // can be reused after the object dies, so the pointer alone proves nothing.
  std::unordered_map<const IPipelineStage*, std::uint64_t> byObject;
};

Registry& registry() {
  static Registry instance;
  return instance;
}

// Drops entries whose object is gone. Both maps share the pruning so a stale
// pointer cannot be handed the handle of a dead object.
void pruneLocked(Registry& r) {
  std::unordered_set<std::uint64_t> dead;
  for (const auto& [handle, weak] : r.byHandle) {
    if (weak.expired()) {
      dead.insert(handle);
    }
  }
  for (auto it = r.byHandle.begin(); it != r.byHandle.end();) {
    it = dead.count(it->first) != 0 ? r.byHandle.erase(it) : std::next(it);
  }
  for (auto it = r.byObject.begin(); it != r.byObject.end();) {
    it = dead.count(it->second) != 0 ? r.byObject.erase(it) : std::next(it);
  }
}

}  // namespace

std::uint64_t stageHandleOf(const std::shared_ptr<IPipelineStage>& stage) {
  if (stage == nullptr) {
    return 0;
  }
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  pruneLocked(r);

  const IPipelineStage* key = stage.get();
  if (const auto it = r.byObject.find(key); it != r.byObject.end()) {
    if (const auto live = r.byHandle.find(it->second);
        live != r.byHandle.end() && live->second.lock().get() == key) {
      return it->second;
    }
    r.byObject.erase(it);
  }

  const std::uint64_t handle = r.next++;
  r.byHandle.emplace(handle, stage);
  r.byObject.emplace(key, handle);
  return handle;
}

std::shared_ptr<IPipelineStage> resolveStage(std::uint64_t handle) {
  if (handle == 0) {
    return nullptr;
  }
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  if (const auto it = r.byHandle.find(handle); it != r.byHandle.end()) {
    if (auto stage = it->second.lock(); stage != nullptr) {
      return stage;
    }
  }
  pruneLocked(r);
  return nullptr;
}

void releaseStage(std::uint64_t handle) {
  if (handle == 0) {
    return;
  }
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  if (const auto it = r.byHandle.find(handle); it != r.byHandle.end()) {
    if (const auto stage = it->second.lock(); stage != nullptr) {
      r.byObject.erase(stage.get());
    }
    r.byHandle.erase(it);
  }
  pruneLocked(r);
}

std::size_t liveStageCount() {
  Registry& r = registry();
  std::lock_guard<std::mutex> lock(r.mutex);
  pruneLocked(r);
  return r.byHandle.size();
}

}  // namespace nitro_onnx::vision
