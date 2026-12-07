#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "nitro_onnx/vision_camera/camera_frame.hpp"
#include "nitro_onnx/vision_camera/frame_scheduler.hpp"

namespace vc = nitro_onnx::vision_camera;
namespace nv = nitro_onnx::vision;

namespace {

int gFailures = 0;

void expect(bool condition, const char* what) {
  if (condition) {
    std::printf("  ok   %s\n", what);
  } else {
    ++gFailures;
    std::printf("  FAIL %s\n", what);
  }
}

struct Counters {
  int leases = 0;   // live leases
  int created = 0;
  int accesses = 0;
  int releases = 0;
};

class TestRelease final : public nv::FrameRelease {
public:
  explicit TestRelease(Counters* counters) : counters_(counters) {}
  void release() noexcept override { ++counters_->releases; }

private:
  Counters* counters_;
};

class TestLease final : public nv::IFrameLease {
public:
  TestLease(Counters* counters, std::uint64_t id) : counters_(counters), id_(id) {
    ++counters_->leases;
    ++counters_->created;
  }
  ~TestLease() override { --counters_->leases; }

  nv::FrameAccess beginAccess() override {
    ++counters_->accesses;
    nv::FrameMetadata metadata;
    metadata.width = 640;
    metadata.height = 480;
    metadata.sequence = id_;
    return nv::FrameAccess{nv::ImageView{}, metadata, std::make_unique<TestRelease>(counters_)};
  }

  std::uint64_t id() const { return id_; }

private:
  Counters* counters_;
  std::uint64_t id_;
};

nv::FrameMetadata metadataFor(std::uint64_t sequence) {
  nv::FrameMetadata metadata;
  metadata.width = 640;
  metadata.height = 480;
  metadata.sequence = sequence;
  return metadata;
}

std::unique_ptr<nv::IFrameLease> leaseFor(Counters* counters, std::uint64_t id) {
  return std::make_unique<TestLease>(counters, id);
}

constexpr std::uint64_t kMs = 1'000'000ull;
constexpr std::uint64_t kFps30Interval = 33'333'333ull;

}  // namespace

int main() {
  std::printf("vision-camera scheduler tests\n");

  // ---- admission -----------------------------------------------------------
  {
    std::printf("\n[admission]\n");
    vc::SchedulerConfig config;
    config.maxFps = 30;
    vc::FrameScheduler scheduler(config);

    expect(!scheduler.admit(0).accepted, "closed scheduler refuses frames");
    scheduler.start();
    vc::Admission first = scheduler.admit(0);
    expect(first.accepted, "first frame after start passes");
    vc::Admission second = scheduler.admit(10 * kMs);
    expect(!second.accepted && second.reason == vc::DropReason::FpsLimit,
           "frame inside the 30fps window is throttled");
    vc::Admission third = scheduler.admit(40 * kMs);
    expect(third.accepted, "frame past the window passes");
    expect(scheduler.stats().droppedFps == 1, "fps drop counted once");
    expect(scheduler.stats().droppedNotRunning == 1, "not-running drop counted");
  }
  {
    std::printf("\n[admission-unlimited]\n");
    vc::SchedulerConfig config;
    config.maxFps = 0;
    vc::FrameScheduler scheduler(config);
    scheduler.start();
    for (int i = 0; i < 5; ++i) scheduler.admit(0);
    expect(scheduler.stats().admitted == 5, "maxFps=0 admits everything");
  }

  // ---- latest --------------------------------------------------------------
  {
    std::printf("\n[policy-latest]\n");
    Counters counters;
    vc::SchedulerConfig config;
    config.policy = vc::FramePolicy::Latest;
    config.maxFps = 0;
    vc::FrameScheduler scheduler(config);
    scheduler.start();

    expect(scheduler.submit(leaseFor(&counters, 1), metadataFor(1), 0), "first frame queued");
    expect(scheduler.queued() == 1, "queue holds one frame");
    expect(scheduler.submit(leaseFor(&counters, 2), metadataFor(2), 0), "second frame replaces it");
    expect(counters.leases == 1, "replaced lease released immediately");
    expect(scheduler.stats().droppedReplaced == 1, "replacement counted");

    auto frame = scheduler.take(0);
    expect(frame != nullptr, "take returns the surviving frame");
    expect(frame->metadata().sequence == 2, "survivor is the newest frame");
    expect(scheduler.inFlight() == 1, "in-flight counted");
    expect(scheduler.take(0) == nullptr, "second take blocked by maxInFlight");
    scheduler.complete();
    expect(scheduler.inFlight() == 0, "complete frees the slot");
  }

  {
    std::printf("\n[latest-full-inflight-empty-queue]\n");
    Counters counters;
    vc::SchedulerConfig config;
    config.policy = vc::FramePolicy::Latest;
    config.maxFps = 0;
    vc::FrameScheduler scheduler(config);
    scheduler.start();

    expect(scheduler.submit(leaseFor(&counters, 1), metadataFor(1), 0), "first frame queued");
    auto running = scheduler.take(0);
    expect(running != nullptr, "first frame is in flight");
    expect(scheduler.queued() == 0, "queue empty while one task runs");
    // In-flight is full and the queue is empty: replacing must not pop an empty
    // queue, the new frame waits for the running task instead.
    expect(scheduler.submit(leaseFor(&counters, 2), metadataFor(2), 0),
           "newest frame waits when only in-flight is busy");
    expect(scheduler.queued() == 1, "exactly one frame waits");
    expect(scheduler.stats().droppedReplaced == 0, "nothing was replaced");
    scheduler.complete();
    auto next = scheduler.take(0);
    expect(next != nullptr && next->metadata().sequence == 2, "the waiting frame runs next");
    scheduler.complete();
  }

  // ---- none ----------------------------------------------------------------
  {
    std::printf("\n[policy-none]\n");
    Counters counters;
    vc::SchedulerConfig config;
    config.policy = vc::FramePolicy::None;
    config.maxFps = 0;
    vc::FrameScheduler scheduler(config);
    scheduler.start();

    expect(scheduler.submit(leaseFor(&counters, 1), metadataFor(1), 0), "first frame queued");
    expect(!scheduler.submit(leaseFor(&counters, 2), metadataFor(2), 0),
           "busy scheduler refuses the second frame");
    expect(counters.leases == 1, "refused lease released immediately");
    expect(scheduler.stats().droppedBackpressure == 1, "backpressure counted");

    auto frame = scheduler.take(0);
    expect(frame != nullptr && frame->metadata().sequence == 1, "the original frame survives");
    scheduler.complete();
    expect(scheduler.submit(leaseFor(&counters, 3), metadataFor(3), 0), "slot free again");
  }

  // ---- stop ----------------------------------------------------------------
  {
    std::printf("\n[stop]\n");
    Counters counters;
    vc::SchedulerConfig config;
    config.maxFps = 0;
    vc::FrameScheduler scheduler(config);
    scheduler.start();
    scheduler.submit(leaseFor(&counters, 1), metadataFor(1), 0);
    scheduler.stop();

    expect(counters.leases == 0, "stop releases the queued lease");
    expect(scheduler.queued() == 0, "stop empties the queue");
    expect(scheduler.stats().droppedReleased == 1, "release counted");
    expect(!scheduler.admit(0).accepted, "stop stops admitting");
    expect(!scheduler.submit(leaseFor(&counters, 2), metadataFor(2), 0), "stop refuses new frames");
  }

  // ---- handle lifecycle ----------------------------------------------------
  {
    std::printf("\n[handle-lifecycle]\n");
    Counters counters;
    auto frame = std::make_shared<vc::CameraFrame>(leaseFor(&counters, 7), metadataFor(7), 100 * kMs);

    expect(frame->metadata().sequence == 7, "metadata readable");
    expect(!frame->closed(), "handle starts open");

    nv::FrameAccess access = frame->beginAccess(0);
    expect(access.valid(), "access issued before deadline");
    expect(counters.accesses == 1, "lease counted the access");

    frame->close();
    expect(frame->closed(), "close marks the handle closed");
    expect(counters.leases == 0, "close releases the lease");
    expect(!frame->beginAccess(0).valid(), "no new access after close");
    expect(access.valid(), "issued access still valid after close");

    access.reset();
    expect(counters.releases == 1, "access released once");

    frame->close();
    expect(counters.leases == 0, "close is idempotent");
  }

  // ---- deadline ------------------------------------------------------------
  {
    std::printf("\n[deadline]\n");
    Counters counters;
    auto frame = std::make_shared<vc::CameraFrame>(leaseFor(&counters, 1), metadataFor(1), 50 * kMs);

    expect(!frame->expired(0), "not expired before deadline");
    expect(frame->expired(50 * kMs), "expired exactly at deadline");
    expect(!frame->beginAccess(60 * kMs).valid(), "expired handle refuses access");
    expect(frame->closed(), "expiry closes the handle");
    expect(counters.leases == 0, "expiry releases the lease");

    vc::SchedulerConfig config;
    config.maxFps = 30;
    vc::FrameScheduler scheduler(config);
    const std::uint64_t deadline = scheduler.deadlineFor(0);
    expect(deadline == static_cast<std::uint64_t>(4.0 / 30.0 * 1e9),
           "deadline is 4 frames at 30fps");

    config.maxFps = 120;  // 4/120 = 33.3ms, still above the floor
    vc::FrameScheduler fast(config);
    expect(fast.deadlineFor(0) >= config.minDeadlineNs, "deadline honours the floor");

    config.maxFps = 1;  // 4s requested, clamped to 1s
    vc::FrameScheduler slow(config);
    expect(slow.deadlineFor(0) == config.maxDeadlineNs, "deadline honours the ceiling");
  }

  // ---- expiry in the queue -------------------------------------------------
  {
    std::printf("\n[queue-expiry]\n");
    Counters counters;
    vc::SchedulerConfig config;
    config.maxFps = 0;
    config.minDeadlineNs = 10 * kMs;
    config.deadlineFactor = 0;  // requested 0 -> floor applies
    vc::FrameScheduler scheduler(config);
    scheduler.start();
    scheduler.admit(0);
    scheduler.submit(leaseFor(&counters, 1), metadataFor(1), 0);

    expect(scheduler.tick(5 * kMs) == 0, "tick before the deadline does nothing");
    expect(scheduler.tick(20 * kMs) == 1, "tick closes the expired frame");
    expect(counters.leases == 0, "expired frame released");
    expect(scheduler.take(20 * kMs) == nullptr, "expired frame never handed out");
    expect(scheduler.stats().expired == 1, "expiry counted once");
  }

  // ---- take does not hand out a stale handle -------------------------------
  {
    std::printf("\n[take-expired]\n");
    Counters counters;
    vc::SchedulerConfig config;
    config.maxFps = 0;
    config.minDeadlineNs = 10 * kMs;
    config.deadlineFactor = 0;
    vc::FrameScheduler scheduler(config);
    scheduler.start();
    scheduler.submit(leaseFor(&counters, 1), metadataFor(1), 0);
    expect(scheduler.take(20 * kMs) == nullptr, "take refuses an already expired frame");
    expect(counters.leases == 0, "refused frame released");
  }

  {
    // A task that gives up without finishing still has to hand its slot back:
    // stop() only empties the queue, so nothing else would ever do it.
    Counters counters;
    vc::SchedulerConfig config;
    config.maxInFlight = 1;
    config.maxFps = 0;
    config.policy = vc::FramePolicy::Latest;
    vc::FrameScheduler scheduler(config);
    scheduler.start();
    scheduler.submit(leaseFor(&counters, 1), metadataFor(1), 0);
    auto frame = scheduler.take(kMs);
    expect(frame != nullptr, "frame taken");
    expect(scheduler.inFlight() == 1, "slot is taken");
    scheduler.abandon();
    expect(scheduler.inFlight() == 0, "abandon returns the slot");

    // A restart must admit frames again; the stuck slot is what broke this.
    scheduler.stop();
    scheduler.start();
    scheduler.submit(leaseFor(&counters, 2), metadataFor(2), 10 * kMs);
    expect(scheduler.take(10 * kMs) != nullptr, "restart still hands frames out");
  }

  std::printf("\n%s (%d failures)\n", gFailures == 0 ? "ALL OK" : "FAILED", gFailures);
  return gFailures == 0 ? 0 : 1;
}
