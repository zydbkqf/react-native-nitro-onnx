#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <jni.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>

#include "platform/TextResource.hpp"

namespace nitro::onnx::text::platform {

namespace {

JavaVM* gJavaVm = nullptr;
std::mutex gEnvironmentMutex;
bool gEnvironmentReady = false;
AAssetManager* gAssets = nullptr;
std::string gCacheDir;

// Calls into Java once: ActivityThread#currentApplication() gives the
// Application, whose getAssets()/getCacheDir() are the only handles the native
// layer needs. Runs on whichever thread asks first; JNIEnv is attached here and
// left attached, because every later read happens on the same Nitro workers.
bool resolveEnvironment() {
  std::unique_lock lock(gEnvironmentMutex);
  if (gEnvironmentReady) return true;
  if (gJavaVm == nullptr) return false;

  JNIEnv* env = nullptr;
  bool attached = false;
  if (gJavaVm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) {
    if (gJavaVm->AttachCurrentThread(&env, nullptr) != JNI_OK) return false;
    attached = true;
  }
  (void)attached;  // keep the thread attached: reads happen from Nitro workers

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
  if (gAssets == nullptr || gCacheDir.empty()) return false;
  gEnvironmentReady = true;
  return true;
}

}  // namespace

void initializeAndroid(void* javaVm) { gJavaVm = static_cast<JavaVM*>(javaVm); }

ReadResult readAppResource(const std::string& path) {
  ReadResult result;
  if (!resolveEnvironment()) {
    result.error = "assets are unavailable: no AAssetManager (JNI_OnLoad never ran?)";
    return result;
  }
  AAsset* asset = AAssetManager_open(gAssets, path.c_str(), AASSET_MODE_BUFFER);
  if (asset == nullptr) {
    result.error = "asset not found: " + path;
    return result;
  }
  const off_t length = AAsset_getLength(asset);
  result.bytes.resize(static_cast<size_t>(length));
  if (length > 0) {
    const int read = AAsset_read(asset, result.bytes.data(), static_cast<size_t>(length));
    if (read < 0) {
      result.error = "asset could not be read: " + path;
      result.bytes.clear();
      AAsset_close(asset);
      return result;
    }
  }
  AAsset_close(asset);
  result.ok = true;
  return result;
}

PathResult resolveAppResourcePath(const std::string& path) {
  PathResult result;
  // Libraries that open files (cppjieba) need a real path, so the asset is
  // copied into the app cache once and reused by size.
  const ReadResult bytes = readAppResource(path);
  if (!bytes.ok) {
    result.error = bytes.error;
    return result;
  }
  if (gCacheDir.empty()) {
    result.error = "cache directory is unavailable, cannot materialize " + path;
    return result;
  }
  std::string name = path;
  for (char& c : name) {
    if (c == '/') c = '_';
  }
  const std::string target = gCacheDir + "/nni-text-" + std::to_string(bytes.bytes.size()) + "-" + name;

  std::ifstream existing(target, std::ios::binary | std::ios::ate);
  if (existing && static_cast<size_t>(existing.tellg()) == bytes.bytes.size()) {
    result.path = target;
    result.ok = true;
    return result;
  }
  existing.close();

  std::ofstream out(target, std::ios::binary | std::ios::trunc);
  if (!out) {
    result.error = "could not write materialized asset: " + target;
    return result;
  }
  out.write(bytes.bytes.data(), static_cast<std::streamsize>(bytes.bytes.size()));
  out.close();
  result.path = target;
  result.ok = true;
  return result;
}

ReadResult readAbsoluteFile(const std::string& path) {
  ReadResult result;
  std::ifstream stream(path, std::ios::binary);
  if (!stream) {
    result.error = "file could not be opened: " + path;
    return result;
  }
  result.bytes.assign(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
  result.ok = true;
  return result;
}

}  // namespace nitro::onnx::text::platform
