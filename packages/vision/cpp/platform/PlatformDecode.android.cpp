#include "nitro_onnx/vision/platform_decode.hpp"

#if defined(__ANDROID__)

#include <android/log.h>
#include <jni.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <string>

#include "internal/format_convert.hpp"
#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {

namespace {

// The Java decoder lives in the app class loader, which is not visible from a
// natively attached worker thread. JNI_OnLoad resolves it while the calling
// class loader is still current and keeps a global reference.
JavaVM* gVm = nullptr;
jclass gDecoderClass = nullptr;
jmethodID gProbe = nullptr;
jmethodID gDecodeInto = nullptr;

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
  gProbe = env->GetStaticMethodID(gDecoderClass, "probe", "([BIIJZ)[I");
  gDecodeInto = env->GetStaticMethodID(
      gDecoderClass, "decodeInto",
      "([BLjava/nio/ByteBuffer;IIIIJ)Ljava/nio/ByteBuffer;");
  if (gProbe == nullptr || gDecodeInto == nullptr) {
    env->ExceptionClear();
    __android_log_print(ANDROID_LOG_ERROR, "VISION",
                        "platform decoder methods not found");
  }
}

bool platformDecodeAvailable() noexcept {
  return gVm != nullptr && gDecoderClass != nullptr && gProbe != nullptr &&
         gDecodeInto != nullptr;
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
  if (options.scaleDenomHint != 1) {
    throw Error(Error::Code::UnsupportedOperation,
                "platform decode: scaleDenomHint is not supported");
  }
  const PixelFormatInfo targetInfo = describe(options.targetFormat);
  if (targetInfo.planeCount != 1 || targetInfo.planes[0].bytesPerComponent != 1) {
    throw Error(Error::Code::UnsupportedFormat,
                "platform decode: targetFormat must be a single-plane 8-bit format");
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

  LocalRef bounds(
      env, env->CallStaticObjectMethod(
               gDecoderClass, gProbe, input.get(),
               static_cast<jint>(options.maxWidth),
               static_cast<jint>(options.maxHeight),
               static_cast<jlong>(options.maxDecodedBytes),
               options.orientation == Orientation::Apply ? JNI_TRUE : JNI_FALSE));
  if (env->ExceptionCheck()) {
    throw Error(Error::Code::DecodeFailed, takeJavaException(env));
  }
  jintArray boundsArray = static_cast<jintArray>(bounds.get());
  if (boundsArray == nullptr) {
    throw Error(Error::Code::DecodeFailed, "platform decode: no bounds");
  }
  jint extent[3];
  if (env->GetArrayLength(boundsArray) < 3) {
    throw Error(Error::Code::DecodeFailed, "platform decode: bounds array is short");
  }
  env->GetIntArrayRegion(boundsArray, 0, 3, extent);
  // A pending exception makes every later JNI call undefined behaviour, and
  // `extent` would be garbage in that case.
  if (env->ExceptionCheck()) {
    throw Error(Error::Code::DecodeFailed, takeJavaException(env));
  }
  const std::int32_t width = static_cast<std::int32_t>(extent[0]);
  const std::int32_t height = static_cast<std::int32_t>(extent[1]);
  const std::int32_t orientation = static_cast<std::int32_t>(extent[2]);
  if (width <= 0 || height <= 0) {
    throw Error(Error::Code::DecodeFailed, "platform decode: image has no extent");
  }

  ImageBuffer buffer = ImageBuffer::alloc(width, height, PixelFormat::RGBA8888);
  MutableImageView view = buffer.mutableView();
  const std::int32_t rowStride = static_cast<std::int32_t>(view.planes[0].rowStride);
  const std::size_t pixelBytes = static_cast<std::size_t>(width) * 4;
  const bool swapsAxes = orientation >= 5 && orientation <= 8;
  const std::int32_t rawWidth = swapsAxes ? height : width;
  const std::int32_t rawHeight = swapsAxes ? width : height;

  LocalRef target(
      env, env->NewDirectByteBuffer(view.planes[0].data,
                                    static_cast<jlong>(rowStride) * height));
  if (target.get() == nullptr) {
    env->ExceptionClear();
    throw Error(Error::Code::Internal,
                "platform decode: cannot wrap the output buffer");
  }

  LocalRef scratch(env,
                   env->CallStaticObjectMethod(gDecoderClass, gDecodeInto,
                                               input.get(), target.get(), rowStride,
                                               orientation,
                                               static_cast<jint>(options.maxWidth),
                                               static_cast<jint>(options.maxHeight),
                                               static_cast<jlong>(options.maxDecodedBytes)));
  if (env->ExceptionCheck()) {
    throw Error(Error::Code::DecodeFailed, takeJavaException(env));
  }

  jobject scratchBuffer = scratch.get();
  if (orientation != 1 && scratchBuffer == nullptr) {
    throw Error(Error::Code::Internal,
                "platform decode: oriented image was written without a scratch");
  }
  if (scratchBuffer != nullptr) {
    std::uint8_t* source =
        static_cast<std::uint8_t*>(env->GetDirectBufferAddress(scratchBuffer));
    if (source == nullptr) {
      throw Error(Error::Code::Internal,
                  "platform decode: scratch is not a direct buffer");
    }
    const std::size_t rawBytes =
        static_cast<std::size_t>(rawWidth) * static_cast<std::size_t>(rawHeight) * 4;
    if (env->GetDirectBufferCapacity(scratchBuffer) <
        static_cast<jlong>(rawBytes)) {
      throw Error(Error::Code::Internal,
                  "platform decode: scratch is smaller than the image");
    }

    std::uint8_t* destination = view.planes[0].data;
    for (std::int32_t y = 0; y < height; ++y) {
      std::uint8_t* row = destination + static_cast<std::size_t>(y) * rowStride;
      if (orientation == 1) {
        std::memcpy(row, source + static_cast<std::size_t>(y) * pixelBytes,
                    pixelBytes);
        continue;
      }
      for (std::int32_t x = 0; x < width; ++x) {
        std::int32_t sx = x;
        std::int32_t sy = y;
        switch (orientation) {
          case 2: sx = rawWidth - 1 - x; break;
          case 3: sx = rawWidth - 1 - x; sy = rawHeight - 1 - y; break;
          case 4: sy = rawHeight - 1 - y; break;
          case 5: sx = y; sy = x; break;
          case 6: sx = y; sy = rawHeight - 1 - x; break;
          case 7: sx = rawWidth - 1 - y; sy = rawHeight - 1 - x; break;
          case 8: sx = rawWidth - 1 - y; sy = x; break;
          default: break;
        }
        const std::uint8_t* pixel =
            source + (static_cast<std::size_t>(sy) * rawWidth + sx) * 4;
        std::memcpy(row + static_cast<std::size_t>(x) * 4, pixel, 4);
      }
    }
  }
  return internal::convertFromRgba(std::move(buffer), options.targetFormat);
}

}  // namespace nitro_onnx::vision

#endif  // __ANDROID__
