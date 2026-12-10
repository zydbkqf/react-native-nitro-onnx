#include <jni.h>

#include "NitroOnnxTextOnLoad.hpp"
#include "platform/TextResource.hpp"

// The one JNI_OnLoad for this .so. Nitrogen emits `initialize(vm)`, which owns
// the fbjni registration and the HybridObject constructors; calling it here
// keeps a single initialization chain instead of registering twice.
//
// The platform layer also needs the VM: Android assets and the cache directory
// are reachable only through JNI (Application#getAssets / getCacheDir).
JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  ::nitro::onnx::text::platform::initializeAndroid(vm);
  return margelo::nitro::onnx::text::initialize(vm);
}
