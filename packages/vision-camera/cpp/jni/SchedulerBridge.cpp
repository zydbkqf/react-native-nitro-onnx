// JNI surface for the Kotlin hybrid objects. Everything here moves scalars and
// one opaque handle; pixels never cross this boundary.
//
// The handle is a FrameScheduler owned by C++: the Kotlin object only stores its
// address, so the scheduling logic keeps the single implementation that the host
// tests cover.

#include <jni.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "nitro_onnx/vision_camera/camera_frame.hpp"
#include "nitro_onnx/vision_camera/frame_scheduler.hpp"
#include "nitro_onnx/vision_camera/js_stage.hpp"
#include "nitro_onnx/vision_camera/pipeline_json.hpp"
#include "nitro_onnx/vision_camera/pipeline_runner.hpp"
#include "../android/ImageProxyLease.hpp"
#include "../bridge/SchedulerHandle.hpp"

namespace android = nitro_onnx::vision_camera::android;
namespace vc = nitro_onnx::vision_camera;
namespace bridge = nitro_onnx::vision_camera::bridge;

namespace {

using SchedulerHandle = bridge::SchedulerHandle;

SchedulerHandle* toHandle(jlong raw) {
  return reinterpret_cast<SchedulerHandle*>(static_cast<intptr_t>(raw));
}

std::int32_t clampInFlight(jdouble value) {
  if (value < 1.0) return 1;
  if (value > 8.0) return 8;
  return static_cast<std::int32_t>(value);
}

// Pipeline text crosses as UTF-8 bytes, not as a jstring: GetStringUTFChars
// hands back modified UTF-8, where a surrogate pair is two three-byte halves
// instead of one four-byte code point. Any context carrying an emoji would then
// arrive at the stages corrupt. Bytes have no such ambiguity.
std::string readUtf8(JNIEnv* env, jbyteArray bytes) {
  if (bytes == nullptr) return {};
  const jsize length = env->GetArrayLength(bytes);
  std::string out;
  out.resize(static_cast<std::size_t>(length));
  if (length > 0) env->GetByteArrayRegion(bytes, 0, length, reinterpret_cast<jbyte*>(out.data()));
  return out;
}

jbyteArray writeUtf8(JNIEnv* env, const std::string& text) {
  jbyteArray bytes = env->NewByteArray(static_cast<jsize>(text.size()));
  if (bytes != nullptr && !text.empty()) {
    env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(text.size()),
                            reinterpret_cast<const jbyte*>(text.data()));
  }
  return bytes;
}

jdoubleArray writePair(JNIEnv* env, jdouble first, jdouble second) {
  jdouble values[2] = {first, second};
  jdoubleArray out = env->NewDoubleArray(2);
  if (out != nullptr) env->SetDoubleArrayRegion(out, 0, 2, values);
  return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeCreate(
    JNIEnv*, jclass, jint policy, jdouble maxFps, jdouble maxInFlight, jdouble deadlineFactor,
    jdouble minDeadlineNs, jdouble maxDeadlineNs) {
  vc::SchedulerConfig config;
  config.policy = policy == 0 ? vc::FramePolicy::Latest : vc::FramePolicy::None;
  config.maxFps = maxFps;
  config.maxInFlight = clampInFlight(maxInFlight);
  if (deadlineFactor > 0.0) config.deadlineFactor = deadlineFactor;
  if (minDeadlineNs > 0.0) config.minDeadlineNs = static_cast<std::uint64_t>(minDeadlineNs);
  if (maxDeadlineNs > 0.0) config.maxDeadlineNs = static_cast<std::uint64_t>(maxDeadlineNs);
  return static_cast<jlong>(reinterpret_cast<intptr_t>(new SchedulerHandle(config)));
}

JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeDestroy(
    JNIEnv*, jclass, jlong handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return;
  // release() withdraws the frame too: a worker still waiting on its JS function
  // must not finish the timeout before the handle goes away. The cancellation
  // object is shared, so frames in flight keep it alive past this delete.
  h->cancelRun();
  delete h;
}

JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeStart(
    JNIEnv*, jclass, jlong handle) {
  auto* h = toHandle(handle);
  if (h != nullptr) {
    h->scheduler.start();
    // A new measurement window: the latency distribution describes this run.
    h->resetElapsed(android::nowNs());
  }
}

// Drives the expiry sweep. Called by the Kotlin deadline ticker; without it,
// expired frames are only caught lazily on the next beginAccess().
JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeTick(
    JNIEnv*, jclass, jlong handle) {
  auto* h = toHandle(handle);
  if (h != nullptr) h->scheduler.tick(android::nowNs());
}

JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeStop(
    JNIEnv*, jclass, jlong handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return;
  // A JS stage waiting on its function must not hold stop() for the timeout,
  // and bumping this camera's generation leaves other cameras untouched.
  h->cancelRun();
  h->scheduler.stop();
}

JNIEXPORT jboolean JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeRunning(
    JNIEnv*, jclass, jlong handle) {
  auto* h = toHandle(handle);
  return static_cast<jboolean>(h != nullptr && h->scheduler.running());
}

// Nineteen values, in the order of the generated `CameraStats` struct. A struct
// would need a JNI class wrapper; an array keeps the boundary dumb. The last five
// are the latency distribution, its sample count and the measurement window.
JNIEXPORT jdoubleArray JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeStats(
    JNIEnv* env, jclass, jlong handle) {
  constexpr jsize kFieldCount = 19;
  jdouble values[kFieldCount] = {};
  if (auto* h = toHandle(handle)) {
    const vc::SchedulerStats s = h->scheduler.stats();
    const auto counters = h->pipelineCounters();
    values[0] = static_cast<jdouble>(s.admitted);
    values[1] = static_cast<jdouble>(s.droppedNotRunning);
    values[2] = static_cast<jdouble>(s.droppedFps);
    values[3] = static_cast<jdouble>(s.droppedBackpressure);
    values[4] = static_cast<jdouble>(s.droppedReplaced);
    values[5] = static_cast<jdouble>(s.droppedReleased);
    values[6] = static_cast<jdouble>(s.taken);
    values[7] = static_cast<jdouble>(s.expired);
    values[8] = static_cast<jdouble>(s.completed);
    values[9] = static_cast<jdouble>(counters.noPipeline);
    values[10] = static_cast<jdouble>(counters.failed);
    values[11] = static_cast<jdouble>(counters.resultDropped);
    // Depth is live state, not a counter, so it comes from the scheduler.
    values[12] = static_cast<jdouble>(h->scheduler.queued());
    values[13] = static_cast<jdouble>(h->scheduler.inFlight());
    const auto elapsed = h->elapsedSnapshot(android::nowNs());
    values[14] = static_cast<jdouble>(elapsed.p50);
    values[15] = static_cast<jdouble>(elapsed.p95);
    values[16] = static_cast<jdouble>(elapsed.p99);
    values[17] = static_cast<jdouble>(elapsed.samples);
    values[18] = static_cast<jdouble>(elapsed.windowNs);
  }
  jdoubleArray result = env->NewDoubleArray(kFieldCount);
  if (result != nullptr) env->SetDoubleArrayRegion(result, 0, kFieldCount, values);
  return result;
}

// A frame handle as Kotlin sees it: an address to a shared_ptr. Releasing the
// last reference is what runs the lease deleter, so a leaked handle cannot pin a
// platform buffer past its deadline.
JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridCameraFrame_nativeReleaseFrame(
    JNIEnv*, jclass, jlong pointer) {
  delete reinterpret_cast<std::shared_ptr<vc::CameraFrame>*>(static_cast<intptr_t>(pointer));
}

// Frame entry. Returns 0 on acceptance, otherwise a SubmitResult code; a refused
// frame is closed here, before the adapter retains anything.
JNIEXPORT jint JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeSubmitFrame(
    JNIEnv* env, jclass, jlong handle, jobject proxy, jlong timestampNs, jlong sequence,
    jint rotationDegrees) {
  auto* h = toHandle(handle);
  if (h == nullptr || proxy == nullptr) return static_cast<jint>(android::SubmitResult::NotRunning);
  return android::submit(env, *h, proxy, timestampNs, sequence, rotationDegrees);
}

// Hands out the next deadline-respecting frame, or 0. Ownership moves to the
// caller; nativeReleaseFrame is the matching release.
JNIEXPORT jlong JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeTake(
    JNIEnv*, jclass, jlong handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return 0;
  auto frame = h->scheduler.take(android::nowNs());
  if (frame == nullptr) return 0;
  return static_cast<jlong>(
      reinterpret_cast<intptr_t>(new std::shared_ptr<vc::CameraFrame>(std::move(frame))));
}

JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeComplete(
    JNIEnv*, jclass, jlong handle) {
  auto* h = toHandle(handle);
  if (h != nullptr) h->scheduler.complete();
}

// A task that will never finish: the frame is already closed by the abandoner,
// only the slot is left to hand back.
JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeAbandon(
    JNIEnv*, jclass, jlong handle) {
  auto* h = toHandle(handle);
  if (h != nullptr) h->scheduler.abandon();
}

// Installs the pipeline: one stage handle plus one JSON context per stage.
// Returns [stageCount, missingIndex]; a negative index means every handle
// resolved, -2 means a context failed to parse so nothing was installed, -3
// means the call itself failed (JNI error, exception, allocation).
JNIEXPORT jdoubleArray JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeSetPipeline(
    JNIEnv* env, jclass, jlong handle, jdoubleArray stageHandles, jobjectArray contextsUtf8) {
  auto* h = toHandle(handle);
  if (h == nullptr || stageHandles == nullptr || contextsUtf8 == nullptr) {
    return writePair(env, 0, -2);
  }
  try {
    const jsize count = env->GetArrayLength(stageHandles);
    if (env->GetArrayLength(contextsUtf8) != count) return writePair(env, 0, -2);

    std::vector<vc::PipelineEntry> entries;
    entries.reserve(static_cast<std::size_t>(count));
    for (jsize i = 0; i < count; ++i) {
      jdouble raw = 0;
      env->GetDoubleArrayRegion(stageHandles, i, 1, &raw);
      jbyteArray bytes = static_cast<jbyteArray>(env->GetObjectArrayElement(contextsUtf8, i));
      // A pending exception leaves every later JNI call undefined, so the item
      // is refused here instead of being parsed out of a cleared state.
      const bool failed = env->ExceptionCheck();
      if (failed) {
        env->ExceptionClear();
        if (bytes != nullptr) env->DeleteLocalRef(bytes);
        return writePair(env, 0, -3);
      }
      auto context = vc::parsePipelineContext(readUtf8(env, bytes));
      if (bytes != nullptr) env->DeleteLocalRef(bytes);
      if (context == nullptr) return writePair(env, 0, -2);
      vc::PipelineEntry entry;
      // A handle wider than 2^53 cannot survive the JS number round trip; registry
      // indices never get near it, and setPipeline reports the miss as a dead one.
      entry.stageHandle = static_cast<std::uint64_t>(raw);
      entry.context = std::move(context);
      entries.push_back(std::move(entry));
    }

    const auto installed = h->installPipeline(std::move(entries));
    return writePair(env, installed.first, installed.second);
  } catch (...) {
    // parsePipelineContext and the vectors can throw; nothing may unwind across
    // the JNI boundary.
    return writePair(env, 0, -3);
  }
}

// Packs one snapshot for Java: bytes, {width, height, orientation}, sequence.
// The sequence travels as a boxed Long: a jint field would truncate past 2^31
// and every later nativeConsumeSnapshot/nativeReleaseSnapshot would then miss
// the entry, which looks exactly like a leaked reservation.
//
// Every JNI call below can leave a pending exception (OOM on a region copy,
// ArrayStoreException on an element set). Returning a non-null array with a
// pending exception would be read as a successful handoff and the reservation
// would never be given back, so any failure clears the exception and returns
// null — the caller then treats it exactly like a failed encode.
jobjectArray buildCaptureArray(JNIEnv* env, const vc::FrameSnapshot& snapshot) {
  jbyteArray bytes = env->NewByteArray(static_cast<jsize>(snapshot.nv12.size()));
  if (bytes == nullptr) {
    env->ExceptionClear();
    return nullptr;
  }
  env->SetByteArrayRegion(bytes, 0, static_cast<jsize>(snapshot.nv12.size()),
                          reinterpret_cast<const jbyte*>(snapshot.nv12.data()));
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    env->DeleteLocalRef(bytes);
    return nullptr;
  }

  jint shape[3] = {snapshot.width, snapshot.height, static_cast<jint>(snapshot.orientation)};
  jintArray shapeArray = env->NewIntArray(3);
  if (shapeArray == nullptr) {
    env->ExceptionClear();
    env->DeleteLocalRef(bytes);
    return nullptr;
  }
  env->SetIntArrayRegion(shapeArray, 0, 3, shape);
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    env->DeleteLocalRef(bytes);
    env->DeleteLocalRef(shapeArray);
    return nullptr;
  }

  jclass longClass = env->FindClass("java/lang/Long");
  jmethodID valueOf =
      longClass != nullptr ? env->GetStaticMethodID(longClass, "valueOf", "(J)Ljava/lang/Long;")
                           : nullptr;
  if (valueOf == nullptr) {
    env->ExceptionClear();
    if (longClass != nullptr) env->DeleteLocalRef(longClass);
    env->DeleteLocalRef(bytes);
    env->DeleteLocalRef(shapeArray);
    return nullptr;
  }
  jobject boxed = env->CallStaticObjectMethod(
      longClass, valueOf, static_cast<jlong>(snapshot.sequence));
  env->DeleteLocalRef(longClass);
  if (boxed == nullptr || env->ExceptionCheck()) {
    env->ExceptionClear();
    if (boxed != nullptr) env->DeleteLocalRef(boxed);
    env->DeleteLocalRef(bytes);
    env->DeleteLocalRef(shapeArray);
    return nullptr;
  }

  // The element class, not Object[]: NewObjectArray takes the type of the
  // elements, and passing the array class builds an Object[][] that rejects a
  // byte[] with ArrayStoreException.
  jclass arrayClass = env->FindClass("java/lang/Object");
  if (arrayClass == nullptr) {
    env->ExceptionClear();
    env->DeleteLocalRef(bytes);
    env->DeleteLocalRef(shapeArray);
    env->DeleteLocalRef(boxed);
    return nullptr;
  }
  jobjectArray out = env->NewObjectArray(3, arrayClass, nullptr);
  if (out == nullptr || env->ExceptionCheck()) {
    env->ExceptionClear();
    out = nullptr;
  } else {
    const jobject elements[3] = {bytes, shapeArray, boxed};
    for (jint i = 0; i < 3; ++i) {
      env->SetObjectArrayElement(out, i, elements[i]);
      // A store can fail even between compatible types; a half-filled array
      // must never reach the caller, and no pending exception may survive the
      // JNI call that raised it.
      if (env->ExceptionCheck()) {
        env->ExceptionClear();
        env->DeleteLocalRef(out);
        out = nullptr;
        break;
      }
    }
  }
  env->DeleteLocalRef(bytes);
  env->DeleteLocalRef(shapeArray);
  env->DeleteLocalRef(boxed);
  env->DeleteLocalRef(arrayClass);
  return out;
}

// Runs one frame: take, access, run, complete. Returns PipelineStatus (0..4) or 5
// when nothing was queued. Called from the worker the Kotlin side owns, so a slow
// stage delays the next frame instead of the camera thread.
// The analysed frame with this sequence, as dense NV12 plus its shape.
// Returns [byte[], int[]{width, height, orientation}, Long sequence] and leaves
// the entry in the ring: the encode after this call can still fail, and the
// caller must be able to retry. nativeConsumeSnapshot confirms the handoff;
// nativeReleaseSnapshot drops the reservation after a failed encode.
JNIEXPORT jobjectArray JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeCaptureFrame(
    JNIEnv* env, jclass, jlong handle, jlong sequence) {
  auto* h = toHandle(handle);
  if (h == nullptr) return nullptr;
  vc::FrameSnapshot snapshot;
  // Acquire reserves the sequence: a second concurrent capture of the same frame
  // must not also encode and report success. Null here means unknown/evicted, or
  // already being captured. A copy that runs out of memory throws before it
  // reserves anything, and a C++ exception must not cross into Java.
  try {
    if (h->acquireSnapshot(static_cast<long long>(sequence), snapshot) !=
        SchedulerHandle::SnapshotLease::kAcquired) {
      return nullptr;
    }
  } catch (...) {
    return nullptr;
  }

  // From here on the sequence is reserved. Every exit that does not hand the
  // bytes to Java gives it back: an OOM here is otherwise a permanent pin, and
  // four of them wedge the ring.
  const long long reserved = static_cast<long long>(snapshot.sequence);
  try {
    jobjectArray out = buildCaptureArray(env, snapshot);
    if (out != nullptr) return out;
  } catch (...) {
    // bad_alloc while copying the pixels: same treatment as a JNI failure.
  }
  h->releaseSnapshot(reserved);
  return nullptr;
}

// Drops the reservation after a failed encode or allocation, keeping the entry
// retryable. Idempotent: the ring may have evicted it meanwhile.
JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeReleaseSnapshot(
    JNIEnv*, jclass, jlong handle, jlong sequence) {
  auto* h = toHandle(handle);
  if (h == nullptr) return;
  h->releaseSnapshot(static_cast<long long>(sequence));
}

JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeConsumeSnapshot(
    JNIEnv*, jclass, jlong handle, jlong sequence) {
  auto* h = toHandle(handle);
  if (h == nullptr) return;
  h->consumeSnapshot(static_cast<long long>(sequence));
}

// Frame pump, split out so the JNI entry can catch anything a stage throws.
// Returns PipelineStatus (0..4) or 5 when no frame was queued.
jint runPipeline(SchedulerHandle& h) {
  auto snapshot = h.snapshot();
  if (snapshot == nullptr || !snapshot->runnable()) {
    h.countNoPipeline();
    return static_cast<jint>(vc::PipelineStatus::NoPipeline);
  }

  const std::uint64_t now = android::nowNs();
  // Read before the take: a stop() that lands while the frame is being taken
  // must still cancel it, so the generation may not be captured afterwards.
  const std::uint64_t startGeneration = h.cancellation->generation();
  auto frame = h.scheduler.take(now);
  if (frame == nullptr) return 5;

  const auto metadata = frame->metadata();
  const vc::PipelineRunner runner(snapshot, h.cancellation);
  auto outcome = runner.run(frame->beginAccess(now), startGeneration);
  // Only a frame that produced a result replaces the snapshot: the operator
  // confirms what they see in the overlay, so the stored pixels must be the
  // ones that overlay described. A second access is cheap - the frame is still
  // open, only its deadline is re-checked.
  if (outcome.status == vc::PipelineStatus::Completed) {
    const auto access = frame->beginAccess(now);
    // A second access is cheap but not free: it is rejected once the deadline
    // passed, and then the frame is simply not worth keeping.
    if (access.valid()) h.storeSnapshot(access.view(), metadata);
  }
  frame->close();
  h.scheduler.complete();

  // A frame that expired before the first stage ran is the same symptom as a
  // failed stage from JS's side: it produced no result.
  if (outcome.status != vc::PipelineStatus::Completed) h.countFailed();
  h.recordElapsed(outcome.elapsedNs);
  h.publishResult(vc::pipelineResultJson(outcome, metadata.sequence, metadata.timestampNs),
                  std::move(outcome.payloads));
  return static_cast<jint>(outcome.status);
}

JNIEXPORT jint JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeRunPipeline(
    JNIEnv*, jclass, jlong handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return static_cast<jint>(vc::PipelineStatus::NoPipeline);
  try {
    return runPipeline(*h);
  } catch (...) {
    // A native stage threw (bad_alloc in a payload, a stage's own throw). The
    // frame was already taken, so the slot goes back or the pump stalls forever;
    // nothing is allowed to unwind across the JNI boundary.
    h->scheduler.abandon();
    h->countFailed();
    return static_cast<jint>(vc::PipelineStatus::StageFailed);
  }
}

// Moves the newest result out, or null when there is nothing new.
//
// One call for text and bytes: they describe the same frame, and taking them in
// two calls would let a publish land in between, pairing frame N's JSON with
// frame N+1's vectors.
//
// Layout of the returned Object[]:
//   0: byte[]  JSON (UTF-8; bytes because modified-UTF-8 would split surrogates)
//   1: String[] payload keys
//   2: int[]   payload shapes, two per payload (rows, dims)
//   3: float[] payload values, all payloads concatenated, row-major
JNIEXPORT jobjectArray JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeTakeResult(
    JNIEnv* env, jclass, jlong handle) {
  auto* h = toHandle(handle);
  if (h == nullptr) return nullptr;
  // takeResult moves vectors and strings; a bad_alloc here must become a null
  // return, not an exception crossing the JNI boundary.
  try {
    std::string json;
    std::vector<vc::PipelinePayload> payloads;
    if (!h->takeResult(json, payloads)) {
      return nullptr;
    }

    // Five elements, one batch: json text, keys, element types, shapes (rows,dims
    // pairs), and the bytes of every payload concatenated. Splitting the transfer
    // would let a later frame's bytes pair with this frame's JSON.
    jclass objectClass = env->FindClass("java/lang/Object");
    if (objectClass == nullptr) return nullptr;
    jobjectArray out = env->NewObjectArray(5, objectClass, nullptr);
    if (out == nullptr) return nullptr;

    env->SetObjectArrayElement(out, 0, writeUtf8(env, json));

    const jsize count = static_cast<jsize>(payloads.size());
    jclass stringClass = env->FindClass("java/lang/String");
    jobjectArray keys = env->NewObjectArray(count, stringClass, nullptr);
    jobjectArray types = env->NewObjectArray(count, stringClass, nullptr);
    std::vector<jint> shapes(static_cast<std::size_t>(count) * 2, 0);
    std::vector<std::uint8_t> bytes;
    for (jsize index = 0; index < count; ++index) {
      const auto& payload = payloads[static_cast<std::size_t>(index)];
      // Keys and type names are our own ASCII constants (`embedding`, `faces`,
      // `float32`, `uint8`); a non-ASCII key would need the byte[] treatment the
      // JSON already uses.
      env->SetObjectArrayElement(keys, index, env->NewStringUTF(payload.key.c_str()));
      env->SetObjectArrayElement(types, index, env->NewStringUTF(
          payload.kind == ::nitro_onnx::vision::TensorKind::Uint8 ? "uint8" : "float32"));
      shapes[static_cast<std::size_t>(index) * 2] = static_cast<jint>(payload.rows);
      shapes[static_cast<std::size_t>(index) * 2 + 1] = static_cast<jint>(payload.dims);
      if (payload.kind == ::nitro_onnx::vision::TensorKind::Uint8) {
        bytes.insert(bytes.end(), payload.bytes.begin(), payload.bytes.end());
      } else {
        const auto* first = reinterpret_cast<const std::uint8_t*>(payload.values.data());
        bytes.insert(bytes.end(), first, first + payload.values.size() * sizeof(float));
      }
    }
    env->SetObjectArrayElement(out, 1, keys);
    env->SetObjectArrayElement(out, 2, types);

    jintArray shapeArray = env->NewIntArray(static_cast<jsize>(shapes.size()));
    if (!shapes.empty()) env->SetIntArrayRegion(shapeArray, 0, static_cast<jsize>(shapes.size()), shapes.data());
    env->SetObjectArrayElement(out, 3, shapeArray);

    jbyteArray valueArray = env->NewByteArray(static_cast<jsize>(bytes.size()));
    if (!bytes.empty()) env->SetByteArrayRegion(valueArray, 0, static_cast<jsize>(bytes.size()),
                                                 reinterpret_cast<const jbyte*>(bytes.data()));
    env->SetObjectArrayElement(out, 4, valueArray);

    return out;
  } catch (...) {
    return nullptr;
  }
}

// Deadline or closed, judged here so the JS-facing property can be honest about
// both halves of its contract. Asking this never opens an access.
JNIEXPORT jboolean JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridCameraFrame_nativeFrameExpired(
    JNIEnv*, jclass, jlong pointer) {
  auto* handle = reinterpret_cast<std::shared_ptr<vc::CameraFrame>*>(static_cast<intptr_t>(pointer));
  if (handle == nullptr || *handle == nullptr) return JNI_TRUE;
  return (*handle)->expired(android::nowNs()) ? JNI_TRUE : JNI_FALSE;
}

// One byte at (x, y). Opens a fresh access, reads, and closes it again, so the
// call is safe from the processor thread without holding a guard.
JNIEXPORT jint JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridCameraFrame_nativeSample(
    JNIEnv*, jclass, jlong pointer, jint plane, jint x, jint y) {
  auto* handle = reinterpret_cast<std::shared_ptr<vc::CameraFrame>*>(static_cast<intptr_t>(pointer));
  if (handle == nullptr) return -1;
  auto access = (*handle)->beginAccess(android::nowNs());
  if (!access.valid()) return -1;
  const auto view = access.view();
  if (plane < 0 || static_cast<std::size_t>(plane) >= view.planeCount) return -1;
  const auto& p = view.planes[static_cast<std::size_t>(plane)];
  const std::size_t offset = static_cast<std::size_t>(y) * p.rowStride +
                             static_cast<std::size_t>(x) * p.pixelStride;
  if (p.data == nullptr || offset >= p.size) return -1;
  return static_cast<jint>(p.data[offset]);
}

// width, height, timestampNs, sequence — doubles because JS has no int64.
JNIEXPORT jdoubleArray JNICALL
Java_com_margelo_nitro_onnx_vision_camera_HybridVisionCamera_nativeFrameInfo(
    JNIEnv* env, jclass, jlong pointer) {
  jdouble values[4] = {};
  if (auto* frame = reinterpret_cast<std::shared_ptr<vc::CameraFrame>*>(
          static_cast<intptr_t>(pointer))) {
    const auto meta = (*frame)->metadata();
    values[0] = static_cast<jdouble>(meta.width);
    values[1] = static_cast<jdouble>(meta.height);
    values[2] = static_cast<jdouble>(meta.timestampNs);
    values[3] = static_cast<jdouble>(meta.sequence);
  }
  jdoubleArray out = env->NewDoubleArray(4);
  if (out != nullptr) env->SetDoubleArrayRegion(out, 0, 4, values);
  return out;
}

}  // extern "C"
