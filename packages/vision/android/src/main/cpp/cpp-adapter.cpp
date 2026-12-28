#include <jni.h>
#include <fbjni/fbjni.h>
#include "NitroOnnxVisionOnLoad.hpp"
#include "nitro_onnx/core/version_check.hpp"
#include "nitro_onnx/vision/vision_resource.hpp"

// Defined in PlatformDecode.android.cpp. The app class loader is only current
// during JNI_OnLoad, so the Java platform decoder is resolved here.
extern "C" void nitroVisionCacheAndroidDecoder(JNIEnv* env);

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  // Vision no longer compiles core's sources: the Environment, the session gate
  // and core::Error arrive from libNitroOnnxCore.so. Two resolved copies mean the
  // ABI this binary was compiled against is not the one now in the process, and
  // continuing would reinterpret objects across two libraries. Refusing to load
  // is the only safe answer.
  if (!nitro_onnx::core::assertApiVersion("NitroOnnxVision")) {
    return JNI_ERR;
  }

  JNIEnv* env = nullptr;
  if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) == JNI_OK) {
    nitroVisionCacheAndroidDecoder(env);
  }
  nitro_onnx::vision::platform::initializeAndroid(vm);
  return facebook::jni::initialize(vm, []() {
    margelo::nitro::onnx::vision::registerAllNatives();
  });
}
