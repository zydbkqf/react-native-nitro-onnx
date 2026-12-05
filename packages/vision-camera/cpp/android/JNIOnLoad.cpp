// Registers the hybrid objects when the library is loaded. Nitrogen writes the
// registry, but nothing calls it until JNI_OnLoad does.

#include <jni.h>

#include "ImageProxyLease.hpp"
#include "NitroOnnxVisionCameraOnLoad.hpp"
#include "nitro_onnx/core/version_check.hpp"

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  if (!nitro_onnx::core::assertApiVersion("NitroOnnxVisionCamera")) {
    return JNI_ERR;
  }

  JNIEnv* env = nullptr;
  vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
  // Cache the CameraX classes while FindClass still uses this library's
  // classloader; afterwards it would need the app's loader on the caller thread.
  nitro_onnx::vision_camera::android::initialize(env, vm);
  return margelo::nitro::onnx::vision::camera::initialize(vm);
}
