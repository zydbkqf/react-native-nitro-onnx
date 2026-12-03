#include <jni.h>
#include <fbjni/fbjni.h>
#include "NitroOnnxVisionOnLoad.hpp"

// Defined in PlatformDecode.android.cpp. The app class loader is only current
// during JNI_OnLoad, so the Java platform decoder is resolved here.
extern "C" void nitroVisionCacheAndroidDecoder(JNIEnv* env);

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  JNIEnv* env = nullptr;
  if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK) {
    nitroVisionCacheAndroidDecoder(env);
  }
  return facebook::jni::initialize(vm, []() {
    margelo::nitro::onnx::vision::registerAllNatives();
  });
}
