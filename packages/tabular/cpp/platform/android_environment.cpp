#include "platform/android_environment.hpp"

#if defined(__ANDROID__)

#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <jni.h>

#include <mutex>

namespace nitro::onnx::tabular::platform {

namespace {

JavaVM* gJavaVm = nullptr;
std::mutex gEnvironmentMutex;
bool gEnvironmentReady = false;
AAssetManager* gAssets = nullptr;
std::string gCacheDir;

// Resolves Application#getAssets() off the current Application. The call happens
// from the Nitro worker pool (long-lived threads kept for the process life), so
// the daemon attachment is never what keeps the JVM alive; a synchronous
// HybridObject method already runs on the attached JS thread and needs nothing
// here.
bool resolveEnvironment() {
  std::unique_lock lock(gEnvironmentMutex);
  if (gEnvironmentReady) return true;
  if (gJavaVm == nullptr) return false;

  JNIEnv* env = nullptr;
  if (gJavaVm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) {
    if (gJavaVm->AttachCurrentThreadAsDaemon(&env, nullptr) != JNI_OK) return false;
  }

  jclass activityThread = env->FindClass("android/app/ActivityThread");
  if (activityThread == nullptr) return false;
  jmethodID currentApplication =
      env->GetStaticMethodID(activityThread, "currentApplication", "()Landroid/app/Application;");
  if (currentApplication == nullptr) return false;
  jobject application = env->CallStaticObjectMethod(activityThread, currentApplication);
  if (application == nullptr) return false;

  jclass applicationClass = env->GetObjectClass(application);
  jmethodID getAssets = env->GetMethodID(applicationClass, "getAssets", "()Landroid/content/res/AssetManager;");
  jmethodID getCacheDir = env->GetMethodID(applicationClass, "getCacheDir", "()Ljava/io/File;");
  if (getAssets == nullptr || getCacheDir == nullptr) return false;

  jobject assets = env->CallObjectMethod(application, getAssets);
  if (assets != nullptr) {
    gAssets = AAssetManager_fromJava(env, assets);
  }

  jobject cacheDir = env->CallObjectMethod(application, getCacheDir);
  if (cacheDir != nullptr) {
    jclass fileClass = env->FindClass("java/io/File");
    jmethodID getAbsolutePath = env->GetMethodID(fileClass, "getAbsolutePath", "()Ljava/lang/String;");
    if (getAbsolutePath != nullptr) {
      jstring path = static_cast<jstring>(env->CallObjectMethod(cacheDir, getAbsolutePath));
      if (path != nullptr) {
        const char* chars = env->GetStringUTFChars(path, nullptr);
        if (chars != nullptr) {
          gCacheDir = chars;
          env->ReleaseStringUTFChars(path, chars);
        }
      }
    }
  }
  if (gAssets == nullptr) return false;

  gEnvironmentReady = true;
  return true;
}

}  // namespace

void initializeAndroid(void* javaVm) {
  gJavaVm = static_cast<JavaVM*>(javaVm);
}

AAssetManager* androidAssetManager() {
  if (!resolveEnvironment()) return nullptr;
  return gAssets;
}

void* androidJavaVm() {
  return gJavaVm;
}

std::string androidCacheDirectory() {
  if (!resolveEnvironment()) return {};
  return gCacheDir;
}

}  // namespace nitro::onnx::tabular::platform

#endif  // __ANDROID__
