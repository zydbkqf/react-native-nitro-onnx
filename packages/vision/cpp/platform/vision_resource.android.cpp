#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <jni.h>

#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "nitro_onnx/vision/vision_resource.hpp"

namespace nitro_onnx::vision::platform {

namespace {

JavaVM* gJavaVm = nullptr;
std::mutex gEnvironmentMutex;
bool gEnvironmentReady = false;
AAssetManager* gAssets = nullptr;
std::string gCacheDir;

// Resolves Application#getAssets() and Application#getCacheDir() off the current
// Application. The reader runs from the Nitro worker pool (long-lived threads);
// the daemon attachment can never be the reason the JVM stays alive.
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
  jmethodID getAssets =
      env->GetMethodID(applicationClass, "getAssets", "()Landroid/content/res/AssetManager;");
  jmethodID getCacheDir =
      env->GetMethodID(applicationClass, "getCacheDir", "()Ljava/io/File;");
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

std::vector<std::uint8_t> readAbsoluteFile(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot open file: " + path);
  }
  input.seekg(0, std::ios::end);
  const std::streamoff size = input.tellg();
  if (size <= 0) {
    throw std::runtime_error("file is empty: " + path);
  }
  input.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (!input.read(reinterpret_cast<char*>(bytes.data()), size)) {
    throw std::runtime_error("cannot read file: " + path);
  }
  return bytes;
}

}  // namespace

void initializeAndroid(void* javaVm) {
  std::lock_guard lock(gEnvironmentMutex);
  gJavaVm = static_cast<JavaVM*>(javaVm);
  gEnvironmentReady = false;
  gAssets = nullptr;
  gCacheDir.clear();
}

std::string writableTempRoot() {
  resolveEnvironment();
  return gCacheDir;
}

std::vector<std::uint8_t> readAppResource(const std::string& path) {
  if (path.empty()) {
    throw std::runtime_error("resource path is empty");
  }
  if (path[0] == '/') {
    return readAbsoluteFile(path);
  }
  if (!resolveEnvironment()) {
    throw std::runtime_error("assets unavailable: no AAssetManager (JNI_OnLoad never ran?)");
  }
  AAsset* asset = AAssetManager_open(gAssets, path.c_str(), AASSET_MODE_BUFFER);
  if (asset == nullptr) {
    throw std::runtime_error("asset not found: " + path);
  }
  const off_t length = AAsset_getLength(asset);
  if (length <= 0) {
    AAsset_close(asset);
    throw std::runtime_error("asset is empty or has an invalid length: " + path);
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(length));
  const int read = AAsset_read(asset, bytes.data(), static_cast<std::size_t>(length));
  if (read < 0 || static_cast<off_t>(read) != length) {
    AAsset_close(asset);
    throw std::runtime_error("asset could not be fully read: " + path);
  }
  AAsset_close(asset);
  return bytes;
}

}  // namespace nitro_onnx::vision::platform
