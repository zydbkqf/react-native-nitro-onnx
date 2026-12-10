#include <jni.h>
#include <fbjni/fbjni.h>

#include <android/log.h>

#include <cstdlib>
#include <string>

#include "NitroOnnxSpeechOnLoad.hpp"
#include "ResourceDir.hpp"

namespace {

constexpr const char* kQnnTag = "OnnxSpeechQnn";

// fastrpc splits ADSP_LIBRARY_PATH on ';' — not ':'. If a ':' is used the
// leading entry merges with the next one and fastrpc silently ends up with a
// directory that does not exist, so the Hexagon Skel is never found and
// QnnDevice_create fails with "Failed to call deviceCreate".
constexpr const char kAdspSeparator = ';';

/** True when ADSP_LIBRARY_PATH already contains `dir`. */
bool adspPathContains(const char* dir) {
  const char* current = getenv("ADSP_LIBRARY_PATH");
  if (current == nullptr) {
    return false;
  }
  std::string haystack = std::string(1, kAdspSeparator) + current + kAdspSeparator;
  return haystack.find(std::string(1, kAdspSeparator) + dir + kAdspSeparator) !=
         std::string::npos;
}

/**
 * Puts `dir` in front of ADSP_LIBRARY_PATH. fastrpc resolves the Hexagon Skel
 * from this list, and it only accepts real filesystem paths - an APK entry is
 * not readable by it, which is why Skel binaries ship in assets and are
 * extracted before the first QNN dlopen.
 */
void prependAdspLibraryPath(const std::string& dir) {
  if (adspPathContains(dir.c_str())) {
    return;
  }
  const char* current = getenv("ADSP_LIBRARY_PATH");
  std::string value = dir;
  if (current != nullptr && current[0] != '\0') {
    value += kAdspSeparator;
    value += current;
  }
  setenv("ADSP_LIBRARY_PATH", value.c_str(), 1);
}

}  // namespace

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  return facebook::jni::initialize(vm, []() {
    margelo::nitro::onnx::speech::registerAllNatives();
  });
}

extern "C" JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_speech_OnnxSpeechPackage_setResourceDir(JNIEnv* env, jclass, jstring dir) {
  const char* utf = env->GetStringUTFChars(dir, nullptr);
  margelo::nitro::onnx::speech::setResourceDir(utf);
  env->ReleaseStringUTFChars(dir, utf);
}

extern "C" JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_speech_OnnxSpeechPackage_setDocumentDir(JNIEnv* env, jclass, jstring dir) {
  const char* utf = env->GetStringUTFChars(dir, nullptr);
  margelo::nitro::onnx::speech::setDocumentDir(utf);
  env->ReleaseStringUTFChars(dir, utf);
}

/**
 * Puts `<filesDir>/qnn` in front of ADSP_LIBRARY_PATH. The Skel binaries are
 * extracted there by QnnSkelInstaller, the ContentProvider of
 * @react-native-nitro-onnx/runtime-android-qnn, at process startup; speech only
 * has to make the directory visible to fastrpc before the first QNN dlopen,
 * because ADSP_LIBRARY_PATH is read once when the backend loads its Skel.
 */
extern "C" JNIEXPORT void JNICALL
Java_com_margelo_nitro_onnx_speech_OnnxSpeechPackage_setQnnSkelDir(
    JNIEnv* env, jclass, jstring dir) {
  const char* utf = env->GetStringUTFChars(dir, nullptr);
  if (utf != nullptr) {
    prependAdspLibraryPath(utf);
    env->ReleaseStringUTFChars(dir, utf);
  }
  __android_log_print(ANDROID_LOG_INFO, kQnnTag, "ADSP_LIBRARY_PATH=%s",
                      getenv("ADSP_LIBRARY_PATH") == nullptr ? "(unset)"
                                                            : getenv("ADSP_LIBRARY_PATH"));
}
