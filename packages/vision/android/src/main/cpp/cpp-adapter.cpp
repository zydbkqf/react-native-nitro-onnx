#include <jni.h>
#include <fbjni/fbjni.h>
#include "NitroOnnxVisionOnLoad.hpp"
#include "nitro_onnx/core/version_check.hpp"

// Defined in PlatformDecode.android.cpp. The app class loader is only current
// during JNI_OnLoad, so the Java platform decoder is resolved here.
extern "C" void nitroVisionCacheAndroidDecoder(JNIEnv* env);

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  // Vision no longer compiles core's sources: the Environment, the session gate
  // and core::Error arrive from libNitroOnnxCore.so. If two copies of the package
  // resolved, this is the earliest place to say so.
  nitro_onnx::core::assertApiVersion("NitroOnnxVision");

  JNIEnv* env = nullptr;
  if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK) {
    nitroVisionCacheAndroidDecoder(env);
  }
  return facebook::jni::initialize(vm, []() {
    margelo::nitro::onnx::vision::registerAllNatives();
  });
}
