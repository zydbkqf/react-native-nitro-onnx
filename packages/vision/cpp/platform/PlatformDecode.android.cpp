#include "nitro_onnx/vision/platform_decode.hpp"

#if defined(__ANDROID__)

#include <android/log.h>
#include <jni.h>

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <string>

#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {

namespace {

// The Java decoder lives in the app class loader, which is not visible from a
// natively attached worker thread. JNI_OnLoad resolves it while the calling
// class loader is still current and keeps a global reference.
JavaVM* gVm = nullptr;
jclass gDecoderClass = nullptr;
jmethodID gDecode = nullptr;

std::string javaMessage(JNIEnv* env, jthrowable throwable) {
  jclass throwableClass = env->FindClass("java/lang/Throwable");
  if (throwableClass == nullptr) {
    env->ExceptionClear();
    return "platform decode failed";
  }
  jmethodID toString =
      env->GetMethodID(throwableClass, "toString", "()Ljava/lang/String;");
  std::string message = "platform decode failed";
  if (toString != nullptr) {
    jstring text = static_cast<jstring>(env->CallObjectMethod(throwable, toString));
    if (text != nullptr) {
      const char* chars = env->GetStringUTFChars(text, nullptr);
      if (chars != nullptr) {
        message = chars;
        env->ReleaseStringUTFChars(text, chars);
      }
      env->DeleteLocalRef(text);
    }
  }
  env->DeleteLocalRef(throwableClass);
  return message;
}

std::string takeJavaException(JNIEnv* env) {
  jthrowable throwable = env->ExceptionOccurred();
  env->ExceptionClear();
  if (throwable == nullptr) {
    return "platform decode failed";
  }
  std::string message = javaMessage(env, throwable);
  env->DeleteLocalRef(throwable);
  return message;
}

std::uint32_t readBigEndian32(const std::uint8_t* bytes) {
  return (static_cast<std::uint32_t>(bytes[0]) << 24) |
         (static_cast<std::uint32_t>(bytes[1]) << 16) |
         (static_cast<std::uint32_t>(bytes[2]) << 8) |
         static_cast<std::uint32_t>(bytes[3]);
}

// Attaches the calling thread only when it is not already attached, and detaches
// it again on every exit path, including a throw from ImageBuffer::alloc.
struct ThreadAttachment {
  JavaVM* vm = nullptr;
  JNIEnv* env = nullptr;
  bool attached = false;

  bool attach() {
    if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK) {
      return true;
    }
    if (vm->AttachCurrentThread(&env, nullptr) != JNI_OK) {
      return false;
    }
    attached = true;
    return true;
  }

  ~ThreadAttachment() {
    if (attached) {
      vm->DetachCurrentThread();
    }
  }
};

class LocalRef {
 public:
  LocalRef(JNIEnv* env, jobject ref) : env_(env), ref_(ref) {}
  ~LocalRef() {
    if (ref_ != nullptr) {
      env_->DeleteLocalRef(ref_);
    }
  }
  LocalRef(const LocalRef&) = delete;
  LocalRef& operator=(const LocalRef&) = delete;

  jobject get() const { return ref_; }

 private:
  JNIEnv* env_;
  jobject ref_;
};

}  // namespace

// Called from JNI_OnLoad before the Nitro runtime starts.
extern "C" void nitroVisionCacheAndroidDecoder(JNIEnv* env) {
  if (gDecoderClass != nullptr) {
    return;
  }
  env->GetJavaVM(&gVm);
  jclass local =
      env->FindClass("com/margelo/nitro/onnx/vision/VisionImageDecoder");
  if (local == nullptr) {
    env->ExceptionClear();
    __android_log_print(ANDROID_LOG_ERROR, "VISION",
                        "platform decoder class not found");
    return;
  }
  gDecoderClass = static_cast<jclass>(env->NewGlobalRef(local));
  env->DeleteLocalRef(local);
  if (gDecoderClass == nullptr) {
    return;
  }
  gDecode = env->GetStaticMethodID(gDecoderClass, "decode", "([BIIJ)[B");
  if (gDecode == nullptr) {
    env->ExceptionClear();
    __android_log_print(ANDROID_LOG_ERROR, "VISION",
                        "platform decoder method not found");
  }
}

bool platformDecodeAvailable() noexcept {
  return gVm != nullptr && gDecoderClass != nullptr && gDecode != nullptr;
}

ImageBuffer decodePlatform(const std::uint8_t* bytes, std::size_t size,
                           const DecodeOptions& options) {
  if (!platformDecodeAvailable()) {
    throw Error(Error::Code::UnsupportedOperation,
                "decode: platform image decoder is unavailable");
  }
  if (bytes == nullptr || size == 0) {
    throw Error(Error::Code::InvalidArgument, "decode: empty input");
  }
  if (size > static_cast<std::size_t>(0x7FFFFFFF)) {
    throw Error(Error::Code::InvalidArgument, "decode: input is too large");
  }

  ThreadAttachment thread{gVm, nullptr, false};
  if (!thread.attach()) {
    throw Error(Error::Code::Internal,
                "platform decode: cannot attach the calling thread");
  }
  JNIEnv* env = thread.env;

  LocalRef input(env, env->NewByteArray(static_cast<jint>(size)));
  if (input.get() == nullptr) {
    env->ExceptionClear();
    throw Error(Error::Code::Internal,
                "platform decode: cannot allocate the input buffer");
  }
  env->SetByteArrayRegion(static_cast<jbyteArray>(input.get()), 0,
                          static_cast<jint>(size),
                          reinterpret_cast<const jbyte*>(bytes));

  LocalRef output(
      env,
      env->CallStaticObjectMethod(gDecoderClass, gDecode, input.get(),
                                  static_cast<jint>(options.maxWidth),
                                  static_cast<jint>(options.maxHeight),
                                  static_cast<jlong>(options.maxDecodedBytes)));

  if (env->ExceptionCheck()) {
    throw Error(Error::Code::DecodeFailed, takeJavaException(env));
  }
  jbyteArray outputArray = static_cast<jbyteArray>(output.get());
  if (outputArray == nullptr) {
    throw Error(Error::Code::DecodeFailed, "platform decode: no result");
  }

  const jsize length = env->GetArrayLength(outputArray);
  if (length < 8) {
    throw Error(Error::Code::DecodeFailed, "platform decode: short result");
  }

  std::uint8_t header[8];
  env->GetByteArrayRegion(outputArray, 0, 8, reinterpret_cast<jbyte*>(header));
  const std::int32_t width = static_cast<std::int32_t>(readBigEndian32(header));
  const std::int32_t height =
      static_cast<std::int32_t>(readBigEndian32(header + 4));
  if (width <= 0 || height <= 0) {
    throw Error(Error::Code::DecodeFailed, "platform decode: image has no extent");
  }

  const std::size_t pixelBytes =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4;
  if (static_cast<std::size_t>(length) < 8 + pixelBytes) {
    throw Error(Error::Code::DecodeFailed, "platform decode: truncated result");
  }

  ImageBuffer buffer = ImageBuffer::alloc(width, height, PixelFormat::RGBA8888);
  MutableImageView view = buffer.mutableView();
  const std::size_t rowBytes = static_cast<std::size_t>(width) * 4;
  std::uint8_t* target = view.planes[0].data;
  for (std::int32_t y = 0; y < height; ++y) {
    env->GetByteArrayRegion(
        outputArray, static_cast<jint>(8 + static_cast<std::size_t>(y) * rowBytes),
        static_cast<jint>(rowBytes),
        reinterpret_cast<jbyte*>(target + static_cast<std::size_t>(y) *
                                              view.planes[0].rowStride));
  }
  return buffer;
}

}  // namespace nitro_onnx::vision

#endif  // __ANDROID__
