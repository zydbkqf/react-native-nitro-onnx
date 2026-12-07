#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "nitro_onnx/vision_camera/elapsed_histogram.hpp"
#include "nitro_onnx/vision_camera/frame_scheduler.hpp"
#include <deque>
#include <unordered_set>

#include "nitro_onnx/vision_camera/frame_snapshot.hpp"
#include "nitro_onnx/vision_camera/pipeline_runner.hpp"
#include "nitro_onnx/vision_camera/run_cancellation.hpp"

namespace nitro_onnx::vision_camera::bridge {

// The one C++ object a Kotlin handle points at. Everything else in this package
// is either a value type or a shared_ptr owned by it.
//
// The pipeline lives under its own lock, apart from the scheduler's: a frame
// runs on a worker thread while JS may install a new pipeline, so the runner
// takes a copy of the snapshot and keeps it alive for the whole frame. Replacing
// a pipeline therefore never waits for a running frame — the old snapshot lives
// exactly as long as the frame that borrowed it.
struct SchedulerHandle {
  explicit SchedulerHandle(vision_camera::SchedulerConfig config) : scheduler(config) {}

  // Bumped by stop() and by destroy: a frame already inside the pipeline sees its
  // own camera withdraw it and stops waiting for JS. Shared because a frame on
  // the worker may outlive the handle it started from.
  std::shared_ptr<vision_camera::RunCancellation> cancellation =
      std::make_shared<vision_camera::RunCancellation>();

  void cancelRun() { cancellation->cancel(); }

  // Installs a pipeline and reports the assembly result as [stageCount,
  // missingIndex]; a negative index means every handle resolved.
  std::pair<std::int32_t, std::int32_t> installPipeline(
      std::vector<vision_camera::PipelineEntry> entries) {
    auto snapshot = vision_camera::PipelineSnapshot::assemble(std::move(entries));
    const auto count = static_cast<std::int32_t>(snapshot->size());
    const std::int32_t missing = snapshot->missingIndex();
    std::lock_guard<std::mutex> guard(pipelineMutex);
    pipeline = std::move(snapshot);
    return {count, missing};
  }

  void clearPipeline() {
    std::lock_guard<std::mutex> guard(pipelineMutex);
    pipeline.reset();
  }

  // Null when nothing is installed: the frame is then refused, not run.
  std::shared_ptr<vision_camera::PipelineSnapshot> snapshot() const {
    std::lock_guard<std::mutex> guard(pipelineMutex);
    return pipeline;
  }

  // Depth-1 result slot: the newest result wins, and a result still in the slot
  // is counted as dropped rather than queueing behind the new one. Only JS being
  // slow at taking results reaches that, and it shows up in stats instead of
  // turning into latency on the camera thread.
  void publishResult(std::string json, std::vector<PipelinePayload> payloads = {}) {
    std::lock_guard<std::mutex> guard(pipelineMutex);
    if (hasResult) ++resultDropped;
    pendingResult = std::move(json);
    pendingPayloads = std::move(payloads);
    hasResult = true;
  }

  // Moves the slot out; false when there is nothing new to take. Text and bytes
  // leave together because they describe the same frame: taking them in two
  // calls would let a publish land between them.
  bool takeResult(std::string& out, std::vector<PipelinePayload>& payloads) {
    std::lock_guard<std::mutex> guard(pipelineMutex);
    if (!hasResult) return false;
    out = std::move(pendingResult);
    payloads = std::move(pendingPayloads);
    pendingResult.clear();
    pendingPayloads.clear();
    hasResult = false;
    return true;
  }

  // Called only for a frame that produced a result, from the pipeline worker.
  // The copy is the point: the source frame dies at its deadline.
  //
  // A short ring, not one slot: results reach JS through an asynchronous UI
  // queue, so by the time the operator taps a text the native side may already
  // be several frames ahead. Keeping the last few results by sequence lets the
  // caller ask for the frame whose text they confirmed instead of the newest
  // pixels, which would occasionally be a different image.
  bool storeSnapshot(const vision::ImageView& view, const vision::FrameMetadata& metadata) {
    FrameSnapshot snapshot;
    if (!captureSnapshot(view, metadata, snapshot)) return false;
    std::lock_guard<std::mutex> guard(snapshotMutex);
    if (snapshots.size() >= kSnapshotSlots) {
      // Only an unreserved entry may go: a reserved one is being encoded right
      // now, and evicting it would turn a failed encode into `kNotFound` instead
      // of the retry the acquisition contract promises. When every slot is
      // reserved this frame is the one dropped — the four in the ring are still
      // owed to callers.
      auto victim = std::find_if(snapshots.begin(), snapshots.end(),
                                 [this](const FrameSnapshot& entry) {
                                   return inFlight.count(entry.sequence) == 0;
                                 });
      if (victim == snapshots.end()) return false;
      snapshots.erase(victim);
    }
    snapshots.push_back(std::move(snapshot));
    return true;
  }

  enum class SnapshotLease {
    kAcquired,   // out holds a copy and the caller owns the reservation
    kNotFound,   // unknown sequence, or evicted by the ring
    kBusy,       // another capture already holds this sequence
  };

  // Sequence <= 0 means "the newest result".
  //
  // Reads a copy and leaves the entry in place: handing the bytes over is only
  // one step of saving a photo, and the allocation or encode after this call can
  // still fail. A retry with the same sequence has to remain possible, so the
  // entry is removed by [consumeSnapshot] once, and only once, the caller has
  // actually delivered the result.
  //
  // Every successful acquire reserves the sequence until [releaseSnapshot] or
  // [consumeSnapshot]: otherwise two concurrent captures of the same sequence
  // would both encode and both report success while the contract is one saved
  // photo per sequence.
  SnapshotLease acquireSnapshot(long long sequence, FrameSnapshot& out) {
    std::lock_guard<std::mutex> guard(snapshotMutex);
    if (snapshots.empty()) return SnapshotLease::kNotFound;

    const FrameSnapshot* found = nullptr;
    if (sequence <= 0) {
      found = &snapshots.back();
    } else {
      for (const auto& entry : snapshots) {
        if (static_cast<long long>(entry.sequence) == sequence) {
          found = &entry;
          break;
        }
      }
    }
    if (found == nullptr) return SnapshotLease::kNotFound;

    // Copy first, reserve second: a throwing copy (bad_alloc on the pixel buffer)
    // must not leave a reservation behind, because the caller that would release
    // it never sees a lease. Moving the finished copy out cannot fail for these
    // members, so the reservation is always paired with a usable snapshot.
    FrameSnapshot copy = *found;
    if (!inFlight.insert(found->sequence).second) return SnapshotLease::kBusy;
    out = std::move(copy);
    return SnapshotLease::kAcquired;
  }

  // Encode or allocation failed: drop the reservation but keep the entry, so the
  // caller can retry the same sequence.
  void releaseSnapshot(long long sequence) {
    std::lock_guard<std::mutex> guard(snapshotMutex);
    inFlight.erase(static_cast<std::uint64_t>(sequence));
  }

  // Called after a successful handoff. Unknown or already-consumed sequences are
  // ignored: the ring may have evicted it while the encode was running.
  void consumeSnapshot(long long sequence) {
    std::lock_guard<std::mutex> guard(snapshotMutex);
    inFlight.erase(static_cast<std::uint64_t>(sequence));
    for (auto it = snapshots.begin(); it != snapshots.end(); ++it) {
      if (static_cast<long long>(it->sequence) == sequence) {
        snapshots.erase(it);
        return;
      }
    }
  }

  void countFailed() {
    std::lock_guard<std::mutex> guard(pipelineMutex);
    ++failed;
  }

  // A frame that arrived with nothing installed to run it. Counted here and not
  // in the scheduler: the scheduler accepted it, the pipeline side refused it.
  void countNoPipeline() {
    std::lock_guard<std::mutex> guard(pipelineMutex);
    ++noPipeline;
  }

  // How long a frame took, from the moment the scheduler handed it to the
  // pipeline until the last stage returned. Recorded for every frame that
  // entered the pipeline — a failed frame also occupied the worker, and a
  // percentile over completed frames only would hide exactly the frames that
  // were slow enough to fail.
  void recordElapsed(std::uint64_t ns) {
    std::lock_guard<std::mutex> guard(elapsedMutex);
    elapsed.record(ns);
  }

  // `start()` begins a measurement window: the distribution and the window
  // clock both reset, because a P95 that mixes two runs on different models
  // describes neither. Counters do not reset — they are lifetime totals, and
  // zeroing them on start would make a "how many frames did I drop" question
  // answer differently depending on when it was asked.
  void resetElapsed(std::uint64_t nowNs) {
    std::lock_guard<std::mutex> guard(elapsedMutex);
    elapsed.reset();
    windowStartNs = nowNs;
  }

  struct ElapsedSnapshot {
    std::uint64_t p50 = 0;
    std::uint64_t p95 = 0;
    std::uint64_t p99 = 0;
    std::uint64_t samples = 0;
    // 0 when `start()` has not run yet: there is no window to divide by.
    std::uint64_t windowNs = 0;
  };

  ElapsedSnapshot elapsedSnapshot(std::uint64_t nowNs) const {
    std::lock_guard<std::mutex> guard(elapsedMutex);
    ElapsedSnapshot snapshot;
    snapshot.p50 = elapsed.percentile(0.50);
    snapshot.p95 = elapsed.percentile(0.95);
    snapshot.p99 = elapsed.percentile(0.99);
    snapshot.samples = elapsed.samples();
    snapshot.windowNs = windowStartNs == 0 || nowNs <= windowStartNs ? 0 : nowNs - windowStartNs;
    return snapshot;
  }

  struct Counters {
    std::int64_t failed = 0;
    std::int64_t resultDropped = 0;
    std::int64_t noPipeline = 0;
  };

  Counters pipelineCounters() const {
    std::lock_guard<std::mutex> guard(pipelineMutex);
    return Counters{failed, resultDropped, noPipeline};
  }

  vision_camera::FrameScheduler scheduler;

 private:
  mutable std::mutex pipelineMutex;
  // Null means no pipeline is installed; "no processor" is a Kotlin-side
  // question, so the scheduler never has to tell the two apart.
  std::shared_ptr<vision_camera::PipelineSnapshot> pipeline;
  std::string pendingResult;
  std::vector<PipelinePayload> pendingPayloads;
  bool hasResult = false;
  std::int64_t failed = 0;
  std::int64_t resultDropped = 0;
  std::int64_t noPipeline = 0;

  // At most a handful of results. Four frames of NV12 is a few MB at analysis
  // resolution and covers the UI queue's own depth by a wide margin; storing
  // more would only hold pixels nobody can still be confirming.
  static constexpr std::size_t kSnapshotSlots = 4;

  mutable std::mutex snapshotMutex;
  std::deque<FrameSnapshot> snapshots;
  // Sequences currently being encoded by a caller. Keyed by the resolved
  // sequence (not by the "newest" sentinel), so captureLastFrame and an explicit
  // sequence for the same frame collide as they should.
  std::unordered_set<std::uint64_t> inFlight;

  mutable std::mutex elapsedMutex;
  ElapsedHistogram elapsed;
  std::uint64_t windowStartNs = 0;
};

}  // namespace nitro_onnx::vision_camera::bridge
