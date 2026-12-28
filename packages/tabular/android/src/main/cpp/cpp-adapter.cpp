#include <jni.h>
#include <fbjni/fbjni.h>

#include "NitroOnnxTabularOnLoad.hpp"
#include "nitro_onnx/core/version_check.hpp"
#include "platform/android_environment.hpp"
#include "platform/cache_root.hpp"

JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_tabular_NitroOnnxTabularPackage_nativeSetCacheDir(
    JNIEnv* env, jclass, jstring dir) {
  if (dir == nullptr) {
    return;
  }
  const char* chars = env->GetStringUTFChars(dir, nullptr);
  if (chars == nullptr) {
    return;
  }
  ::nitro::onnx::tabular::platform::setWritableCacheRoot(std::string(chars));
  env->ReleaseStringUTFChars(dir, chars);
}

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  // The session facade and core::Error arrive from libNitroOnnxCore.so. ABI
  // skew between the compiled headers and the resolved .so means object layouts
  // would be reinterpreted across two libraries, so refuse to load instead.
  if (!nitro_onnx::core::assertApiVersion("NitroOnnxTabular")) {
    return JNI_ERR;
  }

  // Android assets resolve off Application#getAssets(); hand the VM to the
  // platform layer once, before the Nitro natives register.
  ::nitro::onnx::tabular::platform::initializeAndroid(vm);

  return facebook::jni::initialize(vm, []() {
    margelo::nitro::onnx::tabular::registerAllNatives();
  });
}
