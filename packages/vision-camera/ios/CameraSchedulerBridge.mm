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
#include "nitro_onnx/vision_camera/pipeline_json.hpp"
#include "nitro_onnx/vision_camera/pipeline_runner.hpp"
#include "../cpp/bridge/SchedulerHandle.hpp"

namespace vc = nitro_onnx::vision_camera;
namespace nv = nitro_onnx::vision;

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
  h->publishResult(vc::pipelineResultJson(outcome, metadata.sequence, metadata.timestampNs),
                   std::move(outcome.payloads));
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
  std::string json;
  std::vector<vc::PipelinePayload> payloads;
  if (!h->takeResult(json, payloads)) return nullptr;

  auto* result = static_cast<VCCameraResult*>(std::calloc(1, sizeof(VCCameraResult)));
  if (result == nullptr) return nullptr;

  result->json = static_cast<char*>(std::malloc(json.size() + 1));
  if (result->json == nullptr) {
    std::free(result);
    return nullptr;
  }
  std::memcpy(result->json, json.data(), json.size());
  result->json[json.size()] = '\0';

  const int count = static_cast<int>(payloads.size());
  result->payloadCount = count;
  result->payloadKeys =
      static_cast<const char**>(std::calloc(static_cast<std::size_t>(count), sizeof(char*)));
  result->payloadTypes =
      static_cast<const char**>(std::calloc(static_cast<std::size_t>(count), sizeof(char*)));
  result->payloadShapes =
      static_cast<const int*>(std::calloc(static_cast<std::size_t>(count) * 2, sizeof(int)));
  std::size_t total = 0;
  for (const auto& payload : payloads) {
    total += payload.kind == ::nitro_onnx::vision::TensorKind::Uint8 ? payload.bytes.size()
                                                       : payload.values.size() * sizeof(float);
  }
  result->payloadBytes = static_cast<const uint8_t*>(std::malloc(total == 0 ? 1 : total));
  result->payloadByteCount = static_cast<long long>(total);

  // A partial failure here would hand Swift arrays it cannot trust; free what
  // exists and report "nothing new" instead.
  if ((count > 0 && (result->payloadKeys == nullptr || result->payloadTypes == nullptr ||
                     result->payloadShapes == nullptr)) ||
      result->payloadBytes == nullptr) {
    VCFreeResult(result);
    return nullptr;
  }

  std::size_t offset = 0;
  for (int index = 0; index < count; ++index) {
    const auto& payload = payloads[static_cast<std::size_t>(index)];
    auto* key = static_cast<char*>(std::malloc(payload.key.size() + 1));
    if (key == nullptr) {
      VCFreeResult(result);
      return nullptr;
    }
    std::memcpy(key, payload.key.data(), payload.key.size());
    key[payload.key.size()] = '\0';
    const_cast<const char**>(result->payloadKeys)[index] = key;

    // Both strings are our own ASCII constants, so a pointer into the static
    // literal is enough — no copy, and no owner to free.
    const_cast<const char**>(result->payloadTypes)[index] =
        payload.kind == ::nitro_onnx::vision::TensorKind::Uint8 ? "uint8" : "float32";

    auto* shapes = const_cast<int*>(result->payloadShapes);
    shapes[index * 2] = static_cast<int>(payload.rows);
    shapes[index * 2 + 1] = static_cast<int>(payload.dims);

    auto* out = const_cast<uint8_t*>(result->payloadBytes) + offset;
    if (payload.kind == ::nitro_onnx::vision::TensorKind::Uint8) {
      if (!payload.bytes.empty()) {
        std::memcpy(out, payload.bytes.data(), payload.bytes.size());
        offset += payload.bytes.size();
      }
    } else if (!payload.values.empty()) {
      const std::size_t size = payload.values.size() * sizeof(float);
      std::memcpy(out, payload.values.data(), size);
      offset += size;
    }
  }
  return result;
}

void VCFreeResult(VCCameraResult* result) {
  if (result == nullptr) return;
  std::free(result->json);
  if (result->payloadKeys != nullptr) {
    for (int index = 0; index < result->payloadCount; ++index) {
      std::free(const_cast<char*>(result->payloadKeys[index]));
    }
    std::free(const_cast<char**>(result->payloadKeys));
  }
  std::free(const_cast<char**>(result->payloadTypes));
  std::free(const_cast<int*>(result->payloadShapes));
  std::free(const_cast<uint8_t*>(result->payloadBytes));
  std::free(result);
}
