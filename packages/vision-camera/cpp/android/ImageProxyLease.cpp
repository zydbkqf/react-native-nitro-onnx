// CameraX ImageProxy -> frame lease. This is the only Android-specific pixel
// code in the package: everything downstream (scheduler, deadline, view checks)
// is shared C++ that the host tests already cover.
//
// Measured rules carried over from the P7-B probe:
//   * the readable span is rowStride x rows, never the ByteBuffer capacity (the
//     4K lane reports capacity = rowStride*rows - 16);
//   * PlaneProxy is an interface, so its methods are looked up on the concrete
//     implementation class (GetMethodID on the interface returns nullptr and the
//     following Call*Method segfaults);
//   * close() and the global ref are both released by the lease deleter, on
//     whatever thread drops the last reference.

#include <jni.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>

#include "nitro_onnx/vision/yuv_layout.hpp"
#include "nitro_onnx/vision_camera/frame_scheduler.hpp"
#include "ImageProxyLease.hpp"
#include "../bridge/SchedulerHandle.hpp"

namespace vc = nitro_onnx::vision_camera;
namespace nv = nitro_onnx::vision;

namespace nitro_onnx::vision_camera::android {

// Return codes for submit() live in the header: Kotlin maps them to the JS
// FrameDropReason union, and both sides must agree on the numbers.
namespace {

// CameraX reports degrees clockwise needed to make the buffer upright, which is
// the same direction FrameOrientation::Rotate90.. name.
nv::FrameOrientation toOrientation(jint degrees) {
  switch (degrees) {
    case 90: return nv::FrameOrientation::Rotate90;
    case 180: return nv::FrameOrientation::Rotate180;
    case 270: return nv::FrameOrientation::Rotate270;
    default: return nv::FrameOrientation::Up;
  }
}

struct ProxyJni {
  JavaVM* vm = nullptr;
  jclass imageProxyClass = nullptr;  // androidx/camera/core/ImageProxy (interface)
  jmethodID getWidth = nullptr;
  jmethodID getHeight = nullptr;
  jmethodID getFormat = nullptr;
  jmethodID getPlanes = nullptr;
};

ProxyJni g_proxy;

JNIEnv* attach(JNIEnv* env, bool* attachedHere) {
  *attachedHere = false;
  if (env != nullptr) return env;
  if (g_proxy.vm == nullptr) return nullptr;
  JNIEnv* out = nullptr;
  if (g_proxy.vm->GetEnv(reinterpret_cast<void**>(&out), JNI_VERSION_1_6) == JNI_OK) return out;
  if (g_proxy.vm->AttachCurrentThread(&out, nullptr) != JNI_OK) return nullptr;
  *attachedHere = true;
  return out;
}

void closeNow(JNIEnv* env, jobject proxy) {
  if (proxy == nullptr) return;
  // Resolved from the object's own class every time: a cached id belongs to the
  // implementation class that was seen first, and invoking it on an instance of
  // another class is undefined behaviour.
  jclass impl = env->GetObjectClass(proxy);
  if (impl == nullptr) return;
  jmethodID close = env->GetMethodID(impl, "close", "()V");
  if (close != nullptr) env->CallVoidMethod(proxy, close);
  env->DeleteLocalRef(impl);
  if (env->ExceptionCheck() != JNI_FALSE) env->ExceptionClear();
}

// Lease deleter: close the ImageProxy, then drop the global reference. Runs on
// whichever thread released the last access.
void releaseGlobalProxy(void* raw) {
  jobject proxy = static_cast<jobject>(raw);
  bool attachedHere = false;
  JNIEnv* env = attach(nullptr, &attachedHere);
  if (env != nullptr) {
    closeNow(env, proxy);
    env->DeleteGlobalRef(proxy);
    if (attachedHere) g_proxy.vm->DetachCurrentThread();
  }
}

std::uint64_t steadyNowNs() {
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now().time_since_epoch())
                                        .count());
}

jint codeFor(vc::DropReason reason) {
  switch (reason) {
    case vc::DropReason::None:
      return static_cast<jint>(SubmitResult::Accepted);
    case vc::DropReason::NotRunning:
      return static_cast<jint>(SubmitResult::NotRunning);
    case vc::DropReason::FpsLimit:
      return static_cast<jint>(SubmitResult::FpsLimit);
    case vc::DropReason::Backpressure:
    case vc::DropReason::Replaced:
    case vc::DropReason::Released:
      return static_cast<jint>(SubmitResult::Backpressure);
  }
  return static_cast<jint>(SubmitResult::Backpressure);
}

// Interface methods are looked up once: they are declared on ImageProxy itself,
// so no instance class is involved. Per-instance methods (close, the plane
// accessors) are resolved per frame instead - caching those would bind them to
// the first implementation class seen. The lock covers two cameras initialising
// at the same time, which would otherwise both create a global reference.
std::mutex& proxyMutex() {
  static std::mutex mutex;
  return mutex;
}

bool ensureMethods(JNIEnv* env) {
  std::lock_guard<std::mutex> lock(proxyMutex());
  if (g_proxy.getPlanes != nullptr) return true;
  if (g_proxy.imageProxyClass == nullptr) return false;

  g_proxy.getWidth = env->GetMethodID(g_proxy.imageProxyClass, "getWidth", "()I");
  g_proxy.getHeight = env->GetMethodID(g_proxy.imageProxyClass, "getHeight", "()I");
  g_proxy.getFormat = env->GetMethodID(g_proxy.imageProxyClass, "getFormat", "()I");
  if (g_proxy.getWidth == nullptr || g_proxy.getHeight == nullptr || g_proxy.getFormat == nullptr) {
    env->ExceptionClear();
    return false;
  }
  // getPlanes() is declared on the interface and returns PlaneProxy[]. Plane
  // accessors are not: they live on the implementation class, so they are
  // resolved per frame from the plane object itself.
  g_proxy.getPlanes = env->GetMethodID(g_proxy.imageProxyClass, "getPlanes",
                                       "()[Landroidx/camera/core/ImageProxy$PlaneProxy;");
  if (g_proxy.getPlanes == nullptr) {
    env->ExceptionClear();
    return false;
  }
  return true;
}

}  // namespace

// Monotonic clock shared with the scheduler and the deadline math.
std::uint64_t nowNs() { return steadyNowNs(); }

void initialize(JNIEnv* env, JavaVM* vm) {
  g_proxy.vm = vm;
  if (env == nullptr) return;
  std::lock_guard<std::mutex> lock(proxyMutex());
  if (g_proxy.imageProxyClass != nullptr) return;
  jclass imageProxy = env->FindClass("androidx/camera/core/ImageProxy");
  if (imageProxy != nullptr) {
    g_proxy.imageProxyClass = static_cast<jclass>(env->NewGlobalRef(imageProxy));
    env->DeleteLocalRef(imageProxy);
  } else {
    env->ExceptionClear();
  }
}

namespace {

// A pending exception makes every later JNI call in this function undefined
// behaviour, so each call is followed by this check. The message is dropped on
// purpose: the frame is refused either way, and reading the throwable would
// call back into Java from a thread that is already unwinding.
bool clearException(JNIEnv* env) {
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return true;
  }
  return false;
}

}  // namespace

jint submit(JNIEnv* env, bridge::SchedulerHandle& handle, jobject proxy, jlong timestampNs,
            jlong sequence, jint rotationDegrees) {
  const std::uint64_t now = steadyNowNs();
  const vc::Admission admission = handle.scheduler.admit(now);
  if (!admission.accepted) {
    // Refused before anything was retained: the cheap drop.
    closeNow(env, proxy);
    return codeFor(admission.reason);
  }

  if (!ensureMethods(env)) {
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::InvalidView);
  }

  const jint width = env->CallIntMethod(proxy, g_proxy.getWidth);
  if (clearException(env)) {
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::InvalidView);
  }
  const jint height = env->CallIntMethod(proxy, g_proxy.getHeight);
  if (clearException(env)) {
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::InvalidView);
  }
  if (width <= 0 || height <= 0) {
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::InvalidView);
  }

  jobjectArray planes = static_cast<jobjectArray>(env->CallObjectMethod(proxy, g_proxy.getPlanes));
  if (clearException(env)) {
    if (planes != nullptr) env->DeleteLocalRef(planes);
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::InvalidView);
  }
  if (planes == nullptr || env->GetArrayLength(planes) < 3) {
    if (planes != nullptr) env->DeleteLocalRef(planes);
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::InvalidView);
  }
  jobject firstPlane = env->GetObjectArrayElement(planes, 0);
  // Plane accessors are resolved from the plane's own class: caching them bound
  // the ids to the first implementation class seen, and calling those on an
  // instance of another class is undefined behaviour.
  jclass planeClass = firstPlane != nullptr ? env->GetObjectClass(firstPlane) : nullptr;
  jmethodID planeRowStride =
      planeClass != nullptr ? env->GetMethodID(planeClass, "getRowStride", "()I") : nullptr;
  jmethodID planePixelStride =
      planeClass != nullptr ? env->GetMethodID(planeClass, "getPixelStride", "()I") : nullptr;
  jmethodID planeBuffer = planeClass != nullptr
                              ? env->GetMethodID(planeClass, "getBuffer", "()Ljava/nio/ByteBuffer;")
                              : nullptr;
  const bool planeMethodsReady = planeClass != nullptr && planeRowStride != nullptr &&
                                 planePixelStride != nullptr && planeBuffer != nullptr;
  if (!planeMethodsReady) {
    if (env->ExceptionCheck()) env->ExceptionClear();
    if (planeClass != nullptr) env->DeleteLocalRef(planeClass);
    if (firstPlane != nullptr) env->DeleteLocalRef(firstPlane);
    env->DeleteLocalRef(planes);
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::InvalidView);
  }
  if (firstPlane != nullptr) env->DeleteLocalRef(firstPlane);

  nv::YuvPlaneDesc desc[3];
  for (int i = 0; i < 3; ++i) {
    jobject plane = env->GetObjectArrayElement(planes, i);
    if (plane == nullptr) {
      env->DeleteLocalRef(planes);
      closeNow(env, proxy);
      return static_cast<jint>(SubmitResult::InvalidView);
    }
    jclass currentClass = env->GetObjectClass(plane);
    const bool sameClass =
        currentClass != nullptr && env->IsSameObject(currentClass, planeClass) == JNI_TRUE;
    if (currentClass != nullptr) env->DeleteLocalRef(currentClass);
    if (!sameClass) {
      env->DeleteLocalRef(plane);
      env->DeleteLocalRef(planes);
      env->DeleteLocalRef(planeClass);
      closeNow(env, proxy);
      return static_cast<jint>(SubmitResult::InvalidView);
    }
    const jint rowStride = env->CallIntMethod(plane, planeRowStride);
    const jint pixelStride = env->CallIntMethod(plane, planePixelStride);
    jobject buffer = env->CallObjectMethod(plane, planeBuffer);
    const void* address = buffer != nullptr ? env->GetDirectBufferAddress(buffer) : nullptr;
    if (clearException(env)) address = nullptr;
    // A negative stride is refused here rather than widened into a huge
    // `size_t`: mapYuv420's size check cannot tell a bogus span from a big one.
    if (rowStride < 0 || pixelStride < 0 || address == nullptr) {
      if (buffer != nullptr) env->DeleteLocalRef(buffer);
      env->DeleteLocalRef(plane);
      env->DeleteLocalRef(planes);
      env->DeleteLocalRef(planeClass);
      closeNow(env, proxy);
      return static_cast<jint>(SubmitResult::InvalidView);
    }
    // Chroma planes are half height; the span is stride x rows, not capacity.
    const std::size_t rows =
        i == 0 ? static_cast<std::size_t>(height) : static_cast<std::size_t>((height + 1) / 2);
    desc[i] = {static_cast<const std::uint8_t*>(address),
               static_cast<std::size_t>(rowStride) * rows,
               static_cast<std::size_t>(rowStride), static_cast<std::size_t>(pixelStride)};
    if (buffer != nullptr) env->DeleteLocalRef(buffer);
    env->DeleteLocalRef(plane);
  }
  env->DeleteLocalRef(planeClass);
  env->DeleteLocalRef(planes);

  const nv::YuvMapping mapping = nv::mapYuv420(width, height, desc);
  if (mapping.layout == nv::YuvLayout::Unsupported) {
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::UnsupportedLayout);
  }
  const nv::ViewCheck check = checkView(mapping.view);
  if (!check.ok()) {
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::InvalidView);
  }

  nv::FrameMetadata metadata;
  // CameraX reports degrees clockwise to make the buffer upright, which is what
  // FrameOrientation::Rotate90.. mean. Keeping it here is what lets the JPEG
  // encoder rotate at all; without it every snapshot is stored sideways.
  metadata.orientation = toOrientation(rotationDegrees);
  metadata.width = width;
  metadata.height = height;
  metadata.format = mapping.view.format;
  metadata.timestampNs = static_cast<std::uint64_t>(timestampNs);
  metadata.sequence = static_cast<std::uint64_t>(sequence);
  // Declared, not detected: CameraX hands out 8-bit YUV_420_888, and the whole
  // Android stack (YuvImage, the JPEG encoder, MediaCodec's 8-bit profiles) treats
  // that stream as BT.601 limited range. Camera2 publishes no key for the YUV
  // matrix, so this is the producer stating its own format rather than a stage
  // guessing one.
  metadata.yuv = nv::YuvMatrix{nv::ColorSpace::BT601, nv::ColorRange::Limited};

  jobject global = env->NewGlobalRef(proxy);
  if (global == nullptr) {
    closeNow(env, proxy);
    return static_cast<jint>(SubmitResult::InvalidView);
  }

  auto lease = std::make_unique<nv::FrameLeaseSource>(
      std::shared_ptr<void>(global, &releaseGlobalProxy), mapping.view, metadata);

  if (!handle.scheduler.submit(std::move(lease), metadata, now)) {
    // Replaced or refused: submit destroyed the lease, which closed the proxy.
    return static_cast<jint>(SubmitResult::Backpressure);
  }
  return static_cast<jint>(SubmitResult::Accepted);
}

}  // namespace nitro_onnx::vision_camera::android
