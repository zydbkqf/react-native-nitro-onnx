#include <cstdint>
#include <cstdio>
#include <vector>

#include "../bridge/SchedulerHandle.hpp"
#include "nitro_onnx/vision_camera/frame_snapshot.hpp"

namespace {

using namespace nitro_onnx;
namespace vc = nitro_onnx::vision_camera;

int failures = 0;

void expect(bool condition, const char* what) {
  if (!condition) {
    std::printf("FAIL: %s\n", what);
    ++failures;
  }
}

vision::ImagePlaneT<const std::uint8_t> plane(const std::vector<std::uint8_t>& bytes,
                                              std::size_t rowStride, std::size_t pixelStride,
                                              std::int32_t width, std::int32_t height) {
  vision::ImagePlaneT<const std::uint8_t> out;
  out.data = bytes.data();
  out.size = bytes.size();
  out.rowStride = rowStride;
  out.pixelStride = pixelStride;
  out.width = width;
  out.height = height;
  return out;
}

vision::FrameMetadata metadata(int width, int height) {
  vision::FrameMetadata meta;
  meta.width = width;
  meta.height = height;
  meta.orientation = vision::FrameOrientation::Rotate90;
  meta.timestampNs = 7;
  meta.sequence = 3;
  return meta;
}

// I420 as Android hands it: luma dense, chroma with pixelStride 2 and padding
// in the row stride. The snapshot must drop the padding and interleave.
void convertsAndroidI420() {
  constexpr std::int32_t w = 3, h = 2;
  std::vector<std::uint8_t> y = {1, 2, 3, 4, 5, 6};
  // Two chroma bytes per row, the second is padding. U then V.
  std::vector<std::uint8_t> u = {10, 0, 20, 0};
  std::vector<std::uint8_t> v = {30, 0, 40, 0};

  vision::ImageView view;
  view.width = w;
  view.height = h;
  view.format = vision::PixelFormat::I420;
  view.planeCount = 3;
  view.planes[0] = plane(y, w, 1, w, h);
  view.planes[1] = plane(u, 4, 2, 2, 1);
  view.planes[2] = plane(v, 4, 2, 2, 1);

  vc::FrameSnapshot snapshot;
  expect(vc::captureSnapshot(view, metadata(w, h), snapshot), "I420 is accepted");
  expect(snapshot.width == w && snapshot.height == h, "size kept");
  expect(snapshot.nv12.size() == 6 + 4, "dense NV12 size");
  expect(snapshot.nv12[0] == 1 && snapshot.nv12[3] == 4, "luma rows are packed");
  // NV12: U first, then V, for each chroma sample.
  expect(snapshot.nv12[6] == 10 && snapshot.nv12[7] == 30, "first sample is U,V");
  expect(snapshot.nv12[8] == 20 && snapshot.nv12[9] == 40, "second sample keeps row order");
  expect(snapshot.orientation == vision::FrameOrientation::Rotate90, "orientation travels");
  expect(snapshot.timestampNs == 7 && snapshot.sequence == 3, "frame identity kept");
}

// iOS hands NV12 already interleaved; the copy must honour a padded row stride.
void convertsIosNv12() {
  constexpr std::int32_t w = 2, h = 2;
  std::vector<std::uint8_t> y = {1, 2, 0, 3, 4, 0};   // stride 3, width 2
  std::vector<std::uint8_t> uv = {10, 30, 0, 20, 40, 0};

  vision::ImageView view;
  view.width = w;
  view.height = h;
  view.format = vision::PixelFormat::NV12;
  view.planeCount = 2;
  view.planes[0] = plane(y, 3, 1, w, h);
  view.planes[1] = plane(uv, 4, 2, 1, 1);

  vc::FrameSnapshot snapshot;
  expect(vc::captureSnapshot(view, metadata(w, h), snapshot), "NV12 is accepted");
  expect(snapshot.nv12.size() == 4 + 2, "NV12 size");
  expect(snapshot.nv12[0] == 1 && snapshot.nv12[3] == 4, "padded luma rows dropped");
  expect(snapshot.nv12[4] == 10 && snapshot.nv12[5] == 30, "UV order kept");
}

// NV21 must come out as NV12, because both encoders expect U before V.
void swapsNv21() {
  // Two chroma samples per row, so one swap cannot make the test pass by luck.
  constexpr std::int32_t w = 4, h = 2;
  std::vector<std::uint8_t> y = {1, 2, 3, 4, 5, 6, 7, 8};
  std::vector<std::uint8_t> vu = {30, 10, 40, 20};

  vision::ImageView view;
  view.width = w;
  view.height = h;
  view.format = vision::PixelFormat::NV21;
  view.planeCount = 2;
  view.planes[0] = plane(y, 4, 1, w, h);
  view.planes[1] = plane(vu, 4, 2, 2, 1);

  vc::FrameSnapshot snapshot;
  expect(vc::captureSnapshot(view, metadata(w, h), snapshot), "NV21 is accepted");
  expect(snapshot.nv12[8] == 10 && snapshot.nv12[9] == 30, "V,U is rewritten to U,V");
  expect(snapshot.nv12[10] == 20 && snapshot.nv12[11] == 40, "second pair swapped");
}

// A format neither encoder can take is refused rather than converted wrongly.
void refusesUnsupportedFormats() {
  std::vector<std::uint8_t> bgra(4 * 2 * 4, 0);
  vision::ImageView view;
  view.width = 2;
  view.height = 2;
  view.format = vision::PixelFormat::BGRA8888;
  view.planeCount = 1;
  view.planes[0] = plane(bgra, 8, 4, 2, 2);

  vc::FrameSnapshot snapshot;
  expect(!vc::captureSnapshot(view, metadata(2, 2), snapshot), "BGRA is refused");
  expect(snapshot.empty(), "nothing was written");

  // A stride that describes more bytes than the adapter vouched for is a lie.
  std::vector<std::uint8_t> small = {1};
  vision::ImageView lie;
  lie.width = 4;
  lie.height = 4;
  lie.format = vision::PixelFormat::NV12;
  lie.planeCount = 2;
  lie.planes[0] = plane(small, 4, 1, 4, 4);
  lie.planes[1] = plane(small, 4, 2, 2, 2);
  vc::FrameSnapshot ignored;
  expect(!vc::captureSnapshot(lie, metadata(4, 4), ignored), "short plane refused");
}

// One saved photo per sequence: a second capture of a frame still on screen,
// or of the same frame through the "newest" path, must not also succeed.
void reservesSequenceWhileCapturing() {
  std::vector<std::uint8_t> y = {1, 2, 3, 4};
  std::vector<std::uint8_t> uv = {10, 20};
  vision::ImageView view;
  view.width = 2;
  view.height = 2;
  view.format = vision::PixelFormat::NV12;
  view.planeCount = 2;
  view.planes[0] = plane(y, 2, 1, 2, 2);
  view.planes[1] = plane(uv, 2, 2, 1, 1);

  vision::FrameMetadata meta = metadata(2, 2);
  meta.sequence = 11;

  vision_camera::SchedulerConfig config;
  vc::bridge::SchedulerHandle handle(config);
  expect(handle.storeSnapshot(view, meta), "snapshot stored");

  vc::FrameSnapshot first;
  expect(handle.acquireSnapshot(11, first) == vc::bridge::SchedulerHandle::SnapshotLease::kAcquired,
         "first capture acquires");
  vc::FrameSnapshot second;
  expect(handle.acquireSnapshot(11, second) == vc::bridge::SchedulerHandle::SnapshotLease::kBusy,
         "concurrent capture of the same sequence is refused");
  expect(handle.acquireSnapshot(-1, second) == vc::bridge::SchedulerHandle::SnapshotLease::kBusy,
         "newest path collides with the held sequence");
  expect(first.nv12.size() == 6 && second.nv12.empty(), "busy attempt wrote nothing");

  // A failed encode hands the reservation back: the same sequence is retryable.
  handle.releaseSnapshot(11);
  vc::FrameSnapshot retry;
  expect(handle.acquireSnapshot(11, retry) == vc::bridge::SchedulerHandle::SnapshotLease::kAcquired,
         "release allows a retry");

  // A successful handoff removes the frame: the sequence is gone for good.
  handle.consumeSnapshot(11);
  vc::FrameSnapshot consumed;
  expect(handle.acquireSnapshot(11, consumed) == vc::bridge::SchedulerHandle::SnapshotLease::kNotFound,
         "consumed sequence is gone");
  expect(handle.acquireSnapshot(-1, consumed) == vc::bridge::SchedulerHandle::SnapshotLease::kNotFound,
         "ring is empty");
}

// Eviction must not take a frame a caller is encoding: the acquisition contract
// promises a failed encode can be retried with the same sequence, and evicting
// the reserved entry turned that retry into kNotFound.
void keepsReservedSnapshotThroughEviction() {
  std::vector<std::uint8_t> y = {1, 2, 3, 4};
  std::vector<std::uint8_t> uv = {10, 20};
  vision::ImageView view;
  view.width = 2;
  view.height = 2;
  view.format = vision::PixelFormat::NV12;
  view.planeCount = 2;
  view.planes[0] = plane(y, 2, 1, 2, 2);
  view.planes[1] = plane(uv, 2, 2, 1, 1);

  auto store = [&](vc::bridge::SchedulerHandle& handle, std::uint64_t sequence) {
    vision::FrameMetadata meta = metadata(2, 2);
    meta.sequence = sequence;
    return handle.storeSnapshot(view, meta);
  };

  vision_camera::SchedulerConfig config;
  vc::bridge::SchedulerHandle handle(config);
  for (std::uint64_t sequence = 1; sequence <= 4; ++sequence) {
    expect(store(handle, sequence), "ring accepts the first four");
  }

  vc::FrameSnapshot held;
  expect(handle.acquireSnapshot(1, held) == vc::bridge::SchedulerHandle::SnapshotLease::kAcquired,
         "sequence 1 is reserved");

  expect(store(handle, 5), "fifth frame evicts an unreserved entry");

  // The encode of 1 fails and hands the reservation back: it must still retry.
  handle.releaseSnapshot(1);
  vc::FrameSnapshot retry;
  expect(handle.acquireSnapshot(1, retry) == vc::bridge::SchedulerHandle::SnapshotLease::kAcquired,
         "eviction skipped the reserved sequence");
  handle.consumeSnapshot(1);

  vc::FrameSnapshot evicted;
  expect(handle.acquireSnapshot(2, evicted) == vc::bridge::SchedulerHandle::SnapshotLease::kNotFound,
         "the oldest unreserved entry is the one that went");
}

// Every slot reserved: the arriving frame is the one dropped, because the four
// in the ring are still owed to their callers.
void refusesStoreWhenEverySlotIsReserved() {
  std::vector<std::uint8_t> y = {1, 2, 3, 4};
  std::vector<std::uint8_t> uv = {10, 20};
  vision::ImageView view;
  view.width = 2;
  view.height = 2;
  view.format = vision::PixelFormat::NV12;
  view.planeCount = 2;
  view.planes[0] = plane(y, 2, 1, 2, 2);
  view.planes[1] = plane(uv, 2, 2, 1, 1);

  vision_camera::SchedulerConfig config;
  vc::bridge::SchedulerHandle handle(config);
  for (std::uint64_t sequence = 1; sequence <= 4; ++sequence) {
    vision::FrameMetadata meta = metadata(2, 2);
    meta.sequence = sequence;
    expect(handle.storeSnapshot(view, meta), "ring accepts the first four");
    vc::FrameSnapshot lease;
    expect(handle.acquireSnapshot(static_cast<long long>(sequence), lease) ==
               vc::bridge::SchedulerHandle::SnapshotLease::kAcquired,
           "each entry is reserved");
  }

  vision::FrameMetadata fifth = metadata(2, 2);
  fifth.sequence = 5;
  expect(!handle.storeSnapshot(view, fifth), "a fully reserved ring refuses the new frame");

  // The reservation still resolves: nothing was stolen from a caller.
  vc::FrameSnapshot stillHeld;
  expect(handle.acquireSnapshot(1, stillHeld) ==
             vc::bridge::SchedulerHandle::SnapshotLease::kBusy,
         "sequence 1 is still reserved, not evicted");
}

}  // namespace

int main() {
  convertsAndroidI420();
  convertsIosNv12();
  swapsNv21();
  refusesUnsupportedFormats();
  reservesSequenceWhileCapturing();
  keepsReservedSnapshotThroughEviction();
  refusesStoreWhenEverySlotIsReserved();
  if (failures == 0) std::printf("frame snapshot: all checks passed\n");
  return failures == 0 ? 0 : 1;
}
