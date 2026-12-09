// iOS counterpart of cpp/jni/SchedulerBridge.cpp: the same C++ scheduler, the
// same handle shape, only the platform lease differs (CVPixelBuffer instead of
// ImageProxy). Everything below the C surface is C++; Swift never sees a
// std:: type.

#import "CameraSchedulerBridge.h"

#import <CoreVideo/CoreVideo.h>

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "nitro_onnx/vision/frame_source.hpp"
#include "nitro_onnx/vision_camera/js_stage.hpp"
#include "nitro_onnx/vision/image_view.hpp"
#include "nitro_onnx/vision/yuv_layout.hpp"
#include "nitro_onnx/vision_camera/camera_frame.hpp"
#include "nitro_onnx/vision_camera/frame_scheduler.hpp"
#include "nitro_onnx/vision_camera/pipeline_frame.hpp"
#include "nitro_onnx/vision_camera/context_binary.hpp"
#include "nitro_onnx/vision_camera/pipeline_json.hpp"
#include "nitro_onnx/vision_camera/pipeline_runner.hpp"
#include "../cpp/bridge/SchedulerHandle.hpp"

namespace vc = nitro_onnx::vision_camera;
namespace nv = nitro_onnx::vision;

// The chroma convention of a captured buffer, read from the buffer itself.
//
// AVFoundation attaches the matrix for every video data output, so this is a
// read, not a guess: `420v` is video range and `420f` is full range, and those are
// the only two formats this bridge accepts. A buffer that carries no attachment
// falls back to what AVFoundation uses for its own camera output at that size,
// which is the same claim a producer would make.
nv::YuvMatrix matrixOf(CVPixelBufferRef buffer) {
  nv::YuvMatrix matrix;
  const OSType format = CVPixelBufferGetPixelFormatType(buffer);
  matrix.range = format == kCVPixelFormatType_420YpCbCr8PlanarFullRange ||
                         format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
                     ? nv::ColorRange::Full
                     : nv::ColorRange::Limited;
  CFTypeRef attachment =
      CVBufferGetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, nullptr);
  if (attachment != nullptr && CFGetTypeID(attachment) == CFStringGetTypeID()) {
    const CFStringRef text = static_cast<CFStringRef>(attachment);
    if (CFStringCompare(text, kCVImageBufferYCbCrMatrix_ITU_R_709_2, 0) == kCFCompareEqualTo) {
      matrix.space = nv::ColorSpace::BT709;
      return matrix;
    }
    if (CFStringCompare(text, kCVImageBufferYCbCrMatrix_ITU_R_601_4, 0) == kCFCompareEqualTo) {
      matrix.space = nv::ColorSpace::BT601;
      return matrix;
    }
  }
  matrix.space = CVPixelBufferGetHeight(buffer) >= 720 ? nv::ColorSpace::BT709
                                                       : nv::ColorSpace::BT601;
  return matrix;
}

namespace {

using CameraHandle = vc::bridge::SchedulerHandle;
using FramePtr = std::shared_ptr<vc::CameraFrame>;

// A CVPixelBuffer that stays locked and retained until the last access is gone.
// The lock is taken on submit and released by the deleter, so the pixel pointers
// handed to the scheduler are valid for exactly as long as the lease lives.
struct LockedBuffer {
  CVPixelBufferRef buffer;
  bool locked;
};

void releaseLockedBuffer(LockedBuffer* state) {
  if (state->locked) {
    CVPixelBufferUnlockBaseAddress(state->buffer, kCVPixelBufferLock_ReadOnly);
  }
  CVPixelBufferRelease(state->buffer);
  delete state;
}

std::uint64_t steadyNowNs() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

int codeFor(vc::DropReason reason) {
  switch (reason) {
    case vc::DropReason::NotRunning: return 1;
    case vc::DropReason::FpsLimit: return 2;
    case vc::DropReason::Backpressure: return 3;
    case vc::DropReason::Released: return 4;
    case vc::DropReason::Replaced: return 3;
    default: return 3;
  }
}

CameraHandle* toHandle(VCCameraHandle handle) { return static_cast<CameraHandle*>(handle); }

FramePtr* toFrame(VCFrameHandle frame) { return static_cast<FramePtr*>(frame); }

}  // namespace


VCCameraHandle VCCameraCreate(int policy, double maxFps, double maxInFlight,
                              double deadlineFactor, double minDeadlineNs,
                              double maxDeadlineNs) {
  vc::SchedulerConfig config;
  config.policy = policy == 0 ? vc::FramePolicy::Latest : vc::FramePolicy::None;
  config.maxFps = maxFps;
  config.maxInFlight = maxInFlight < 1.0 ? 1.0 : (maxInFlight > 8.0 ? 8.0 : maxInFlight);
  if (deadlineFactor > 0.0) config.deadlineFactor = deadlineFactor;
  if (minDeadlineNs > 0.0) config.minDeadlineNs = static_cast<std::uint64_t>(minDeadlineNs);
  if (maxDeadlineNs > 0.0) config.maxDeadlineNs = static_cast<std::uint64_t>(maxDeadlineNs);
  return new CameraHandle(config);
}

void VCCameraDestroy(VCCameraHandle handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return;
  // release() withdraws the frame as well: a worker still waiting on its JS
  // function must not sit out the timeout before the handle goes away. The
  // cancellation is shared, so frames in flight keep it alive past this delete.
  h->cancelRun();
  delete h;
}

void VCCameraStart(VCCameraHandle handle) {
  if (auto* h = toHandle(handle)) {
    h->scheduler.start();
    // A new measurement window: the latency distribution describes this run.
    h->resetElapsed(steadyNowNs());
  }
}

void VCCameraStop(VCCameraHandle handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return;
  // This camera's generation, not a process-wide flag: stopping one view must
  // not withdraw a frame another view is waiting on.
  h->cancelRun();
  h->scheduler.stop();
}

void VCCameraTick(VCCameraHandle handle) {
  if (auto* h = toHandle(handle)) h->scheduler.tick(steadyNowNs());
}

bool VCCameraRunning(VCCameraHandle handle) {
  auto* h = toHandle(handle);
  return h != nullptr && h->scheduler.running();
}

void VCCameraStats(VCCameraHandle handle, double* outValues) {
  auto* h = toHandle(handle);
  if (h == nullptr) {
    for (int i = 0; i < 19; ++i) outValues[i] = 0.0;
    return;
  }
  const vc::SchedulerStats& s = h->scheduler.stats();
  outValues[0] = static_cast<double>(s.admitted);
  outValues[1] = static_cast<double>(s.droppedNotRunning);
  outValues[2] = static_cast<double>(s.droppedFps);
  outValues[3] = static_cast<double>(s.droppedBackpressure);
  outValues[4] = static_cast<double>(s.droppedReplaced);
  outValues[5] = static_cast<double>(s.droppedReleased);
  outValues[6] = static_cast<double>(s.taken);
  outValues[7] = static_cast<double>(s.expired);
  outValues[8] = static_cast<double>(s.completed);
  const auto counters = h->pipelineCounters();
  outValues[9] = static_cast<double>(counters.noPipeline);
  outValues[10] = static_cast<double>(counters.failed);
  outValues[11] = static_cast<double>(counters.resultDropped);
  outValues[12] = static_cast<double>(h->scheduler.queued());
  outValues[13] = static_cast<double>(h->scheduler.inFlight());
  const auto elapsed = h->elapsedSnapshot(steadyNowNs());
  outValues[14] = static_cast<double>(elapsed.p50);
  outValues[15] = static_cast<double>(elapsed.p95);
  outValues[16] = static_cast<double>(elapsed.p99);
  outValues[17] = static_cast<double>(elapsed.samples);
  outValues[18] = static_cast<double>(elapsed.windowNs);
}

int VCCameraSubmit(VCCameraHandle handle, CVPixelBufferRef pixelBuffer, long long timestampNs,
                   long long sequence) {
  auto* h = toHandle(handle);
  if (h == nullptr) return 1;

  // A buffer the scheduler can never use is rejected before admission: counting
  // it as admitted would inflate `admitted` and briefly occupy an in-flight slot
  // for a frame that was never going to run.
  if (pixelBuffer == nullptr) return 6;

  // 420v and 420f are both NV12 on iOS (V follows U); anything else is refused
  // rather than guessed at.
  const OSType pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer);
  if (pixelFormat != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange &&
      pixelFormat != kCVPixelFormatType_420YpCbCr8BiPlanarFullRange) {
    return 5;
  }
  if (CVPixelBufferGetPlaneCount(pixelBuffer) < 2) return 6;

  const std::uint64_t now = steadyNowNs();
  const vc::Admission admission = h->scheduler.admit(now);
  if (!admission.accepted) {
    // Refused before anything was retained: nothing to unlock.
    return codeFor(admission.reason);
  }

  CVPixelBufferRetain(pixelBuffer);
  if (CVPixelBufferLockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly) !=
      kCVReturnSuccess) {
    CVPixelBufferRelease(pixelBuffer);
    return 6;
  }

  const std::int32_t width = static_cast<std::int32_t>(CVPixelBufferGetWidth(pixelBuffer));
  const std::int32_t height = static_cast<std::int32_t>(CVPixelBufferGetHeight(pixelBuffer));

  // Locked before the addresses are read: an unlocked buffer may be backed by
  // memory the process cannot touch.
  nv::YuvPlaneDesc desc[3];
  desc[0].data = static_cast<const std::uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 0));
  desc[0].rowStride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 0);
  desc[0].pixelStride = 1;
  // The span is stride x rows. CVPixelBufferGetDataSize() reports the allocation,
  // which is larger when the last row is padded, so it is not used here.
  desc[0].size = desc[0].rowStride * static_cast<std::size_t>(height);

  desc[1].data = static_cast<const std::uint8_t*>(CVPixelBufferGetBaseAddressOfPlane(pixelBuffer, 1));
  desc[1].rowStride = CVPixelBufferGetBytesPerRowOfPlane(pixelBuffer, 1);
  desc[1].pixelStride = 2;
  desc[1].size = desc[1].rowStride * static_cast<std::size_t>(height / 2);
  // NV12 is one interleaved plane read as two overlapping views: V starts one
  // byte after U, and that one-byte gap is what tells mapYuv420 it is NV12 and
  // not NV21. Leaving plane 2 empty makes the layout unsupported.
  desc[2] = desc[1];
  desc[2].data = desc[1].data + 1;

  const nv::YuvMapping mapping = nv::mapYuv420(width, height, desc);
  if (mapping.layout == nv::YuvLayout::Unsupported) {
    CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferRelease(pixelBuffer);
    return 5;
  }
  if (!nv::checkView(mapping.view).ok()) {
    CVPixelBufferUnlockBaseAddress(pixelBuffer, kCVPixelBufferLock_ReadOnly);
    CVPixelBufferRelease(pixelBuffer);
    return 6;
  }

  nv::FrameMetadata metadata;
  metadata.width = width;
  metadata.height = height;
  metadata.format = mapping.view.format;
  metadata.timestampNs = static_cast<std::uint64_t>(timestampNs);
  metadata.sequence = static_cast<std::uint64_t>(sequence);
  // Declared by the buffer, read by this bridge, consumed by the stages: a
  // camera frame no longer needs the caller to name its colour matrix.
  metadata.yuv = matrixOf(pixelBuffer);

  auto* locked = new LockedBuffer{pixelBuffer, true};
  auto lease = std::make_unique<nv::FrameLeaseSource>(
      std::shared_ptr<void>(locked, &releaseLockedBuffer), mapping.view, metadata);

  if (!h->scheduler.submit(std::move(lease), metadata, now)) {
    // Replaced or refused: the lease was destroyed, which unlocked and released
    // the buffer.
    return 3;
  }
  return 0;
}

VCFrameHandle VCCameraTake(VCCameraHandle handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return nullptr;
  auto frame = h->scheduler.take(steadyNowNs());
  if (frame == nullptr) return nullptr;
  return new FramePtr(std::shared_ptr<vc::CameraFrame>(std::move(frame)));
}

void VCCameraComplete(VCCameraHandle handle) {
  if (auto* h = toHandle(handle)) h->scheduler.complete();
}

void VCCameraAbandon(VCCameraHandle handle) {
  if (auto* h = toHandle(handle)) h->scheduler.abandon();
}

void VCFrameRelease(VCFrameHandle frame) { delete toFrame(frame); }

void VCFrameInfo(VCFrameHandle frame, double* outValues) {
  auto* f = toFrame(frame);
  if (f == nullptr || *f == nullptr) {
    for (int i = 0; i < 4; ++i) outValues[i] = 0.0;
    return;
  }
  outValues[0] = static_cast<double>((*f)->metadata().width);
  outValues[1] = static_cast<double>((*f)->metadata().height);
  outValues[2] = static_cast<double>((*f)->metadata().timestampNs);
  outValues[3] = static_cast<double>((*f)->metadata().sequence);
}

int VCFrameExpired(VCFrameHandle frame) {
  auto* f = toFrame(frame);
  if (f == nullptr || *f == nullptr) return 1;
  return (*f)->expired(steadyNowNs()) ? 1 : 0;
}

int VCFrameSample(VCFrameHandle frame, int plane, int x, int y) {
  auto* f = toFrame(frame);
  if (f == nullptr || *f == nullptr) return -1;
  auto access = (*f)->beginAccess(steadyNowNs());
  if (!access.valid()) return -1;
  const nv::ImageView view = access.view();
  if (plane < 0 || static_cast<std::size_t>(plane) >= view.planeCount) return -1;
  const auto& p = view.planes[static_cast<std::size_t>(plane)];
  const std::size_t offset =
      static_cast<std::size_t>(y) * p.rowStride + static_cast<std::size_t>(x) * p.pixelStride;
  if (p.data == nullptr || offset >= p.size) return -1;
  return static_cast<int>(p.data[offset]);
}


// --- Pipeline ---------------------------------------------------------------
//
// Same three steps as the JNI half: install (handles + JSON contexts), run one
// frame, take the newest result. JSON again, not a struct: the result keys belong
// to the stages, so no fixed record type can carry them.

int VCCameraInstallPipeline(VCCameraHandle handle, int count, const double* stageHandles,
                            const char* const* jsonContexts, int* outStageCount) {
  if (outStageCount != nullptr) *outStageCount = 0;
  auto* h = toHandle(handle);
  if (h == nullptr) return -3;
  if (count < 0 || (count > 0 && (stageHandles == nullptr || jsonContexts == nullptr))) return -3;

  std::vector<vc::PipelineEntry> entries;
  entries.reserve(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    const char* text = jsonContexts[i];
    auto context = vc::parsePipelineContext(text != nullptr ? std::string(text) : std::string());
    if (context == nullptr) return -2;
    vc::PipelineEntry entry;
    // A stage handle above 2^53 cannot survive the JS number round trip; the
    // registry never gets near it, and a mangled handle reports as missing.
    entry.stageHandle = static_cast<std::uint64_t>(stageHandles[i]);
    entry.context = std::move(context);
    entries.push_back(std::move(entry));
  }

  const auto installed = h->installPipeline(std::move(entries));
  if (outStageCount != nullptr) *outStageCount = installed.first;
  return installed.second;
}

int VCCameraRunPipeline(VCCameraHandle handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return static_cast<int>(vc::PipelineStatus::NoPipeline);

  auto snapshot = h->snapshot();
  if (snapshot == nullptr || !snapshot->runnable()) {
    h->countNoPipeline();
    return static_cast<int>(vc::PipelineStatus::NoPipeline);
  }

  const std::uint64_t now = steadyNowNs();
  // Read before the take: a stop() that lands while the frame is being taken
  // must still cancel it, so the generation may not be captured afterwards.
  const std::uint64_t startGeneration = h->cancellation->generation();
  auto frame = h->scheduler.take(now);
  if (frame == nullptr) return 5;

  const auto metadata = frame->metadata();
  const vc::PipelineRunner runner(snapshot, h->cancellation);
  auto outcome = runner.run(frame->beginAccess(now), startGeneration);
  // Only a frame that produced a result replaces the snapshot, so the stored
  // pixels always match the overlay the operator is looking at.
  if (outcome.status == vc::PipelineStatus::Completed) {
    const auto access = frame->beginAccess(now);
    // A second access is cheap but not free: it is rejected once the deadline
    // passed, and then the frame is simply not worth keeping.
    if (access.valid()) h->storeSnapshot(access.view(), metadata);
  }
  frame->close();
  h->scheduler.complete();

  if (outcome.status != vc::PipelineStatus::Completed) h->countFailed();
  h->recordElapsed(outcome.elapsedNs);
  // One blob per frame: meta, overlay primitives, the text lines and the tensors
  // are sections of it, so a result is taken as a single move.
  h->publishFrame(vc::pipelineFrameBinary(outcome, metadata.sequence, metadata.timestampNs));
  return static_cast<int>(outcome.status);
}

VCFrameSnapshot* VCCameraTakeSnapshot(VCCameraHandle handle, long long sequence) {
  auto* h = toHandle(handle);
  if (h == nullptr) return nullptr;
  vc::FrameSnapshot snapshot;
  // A copy on purpose: the caller still has to allocate and encode, and both can
  // fail. The entry only leaves the ring through VCCameraConsumeSnapshot, and
  // the acquisition reserves the sequence so a concurrent capture of the same
  // frame cannot also succeed.
  try {
    if (h->acquireSnapshot(sequence, snapshot) !=
        nitro_onnx::vision_camera::bridge::SchedulerHandle::SnapshotLease::kAcquired) {
      return nullptr;
    }
  } catch (...) {
    // bad_alloc while copying the pixels: nothing was reserved.
    return nullptr;
  }

  // From here on the sequence is reserved. Any failure hands it back: a leaked
  // reservation is a permanent pin, and four of them wedge the ring.
  auto* out = static_cast<VCFrameSnapshot*>(std::calloc(1, sizeof(VCFrameSnapshot)));
  if (out == nullptr) {
    h->releaseSnapshot(sequence);
    return nullptr;
  }
  out->width = snapshot.width;
  out->height = snapshot.height;
  out->orientation = static_cast<int>(snapshot.orientation);
  out->timestampNs = static_cast<long long>(snapshot.timestampNs);
  out->sequence = static_cast<long long>(snapshot.sequence);
  out->byteCount = static_cast<long long>(snapshot.nv12.size());
  out->bytes = static_cast<std::uint8_t*>(std::malloc(snapshot.nv12.size()));
  if (out->bytes == nullptr) {
    std::free(out);
    h->releaseSnapshot(sequence);
    return nullptr;
  }
  std::memcpy(out->bytes, snapshot.nv12.data(), snapshot.nv12.size());
  return out;
}

void VCCameraConsumeSnapshot(VCCameraHandle handle, long long sequence) {
  auto* h = toHandle(handle);
  if (h == nullptr) return;
  h->consumeSnapshot(sequence);
}

void VCCameraReleaseSnapshot(VCCameraHandle handle, long long sequence) {
  auto* h = toHandle(handle);
  if (h == nullptr) return;
  h->releaseSnapshot(sequence);
}

void VCFreeSnapshot(VCFrameSnapshot* snapshot) {
  if (snapshot == nullptr) return;
  std::free(snapshot->bytes);
  std::free(snapshot);
}

VCCameraResult* VCCameraTakeResult(VCCameraHandle handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return nullptr;
  std::vector<std::uint8_t> frame;
  if (!h->takeFrame(frame)) return nullptr;

  auto* result = static_cast<VCCameraResult*>(std::calloc(1, sizeof(VCCameraResult)));
  if (result == nullptr) return nullptr;

  // A malloc'd copy, owned by the caller onwards: Swift wraps it in an
  // ArrayBuffer with no further copy, and frees it when that buffer dies.
  result->frameByteCount = static_cast<long long>(frame.size());
  result->frame = static_cast<uint8_t*>(std::malloc(frame.empty() ? 1 : frame.size()));
  if (result->frame == nullptr) {
    std::free(result);
    return nullptr;
  }
  if (!frame.empty()) std::memcpy(result->frame, frame.data(), frame.size());
  return result;
}

uint8_t* VCTakeResultFrame(VCCameraResult* result) {
  if (result == nullptr) return nullptr;
  auto* frame = result->frame;
  result->frame = nullptr;
  return frame;
}

void VCFreeResult(VCCameraResult* result) {
  if (result == nullptr) return;
  // `frame` is only freed here when the caller never took ownership of it; a
  // consumer that wrapped it in an ArrayBuffer frees that pointer itself and
  // clears this field through VCTakeResultFrame.
  std::free(result->frame);
  std::free(result);
}
