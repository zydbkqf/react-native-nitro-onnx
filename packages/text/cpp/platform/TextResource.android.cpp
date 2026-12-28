#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <jni.h>

#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>

#include "TextErrors.hpp"
#include "assets/android_asset_resolver.hpp"
#include "assets/materialized_assets.hpp"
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
// layer needs.
//
// Thread model, because it decides whether the attachment below leaks. Every path
// that reaches this function was checked, not assumed:
//   - NitroTextTokenizer::segment()
//   - NitroTextPunctuator::load()
//   - NitroTextReadabilityAnalyzer::load()
// all three call resolveJiebaPaths() from inside Promise<>::async, which runs on
// margelo::nitro::ThreadPool::shared() - three workers created once and kept for
// the life of the process. A synchronous HybridObject method would run on the JS
// thread instead, which is already attached as a JVM thread, so it needs nothing
// here either. The attachment is therefore left in place: paying Attach/Detach on
// every read would buy nothing.
//
// It uses AttachCurrentThreadAsDaemon rather than AttachCurrentThread so a worker
// can never be the reason the JVM stays alive. If some future path does resolve
// from a throwaway native thread, that thread keeps its attachment until it exits
// (ART cleans up at thread exit, with a warning) - the rule is to resolve from a
// long-lived thread, and this paragraph is where that rule is written down.
bool resolveEnvironment() {
  std::unique_lock lock(gEnvironmentMutex);
  if (gEnvironmentReady) return true;
  if (gJavaVm == nullptr) return false;

  JNIEnv* env = nullptr;
  if (gJavaVm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) {
    // Daemon attachment: the thread is never the reason the JVM stays alive.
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
  if (gAssets == nullptr || gCacheDir.empty()) return false;
  gEnvironmentReady = true;
  return true;
}

// One instance per process: the per-path locks inside only serialise if the object
// is shared, and the cache root has to be the same one across calls anyway.
std::shared_ptr<assets::MaterializedAssets> materializedAssets() {
  static std::mutex mutex;
  static std::shared_ptr<assets::MaterializedAssets> instance;
  const std::lock_guard<std::mutex> lock(mutex);
  if (instance == nullptr) {
    // A subtree of its own: manifest units live under nitro-text-assets and are
    // purged against the manifest, while these files have no manifest entry to be
    // purged against.
    instance = std::make_shared<assets::MaterializedAssets>(gCacheDir + "/nni-text-unlisted",
                                                            assets::makeAndroidAssetSource(gAssets));
  }
  return instance;
}

}  // namespace

void initializeAndroid(void* javaVm) { gJavaVm = static_cast<JavaVM*>(javaVm); }

std::string cacheDirectory() {
  resolveEnvironment();
  return gCacheDir;
}

std::string writableTempRoot() {
  return cacheDirectory();
}

std::shared_ptr<const assets::AssetSource> appAssetSource() {
  if (!resolveEnvironment()) return nullptr;
  return assets::makeAndroidAssetSource(gAssets);
}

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
    // A short read must not leave a zero-filled tail reported as ok.
    if (read < 0 || static_cast<off_t>(read) != length) {
      result.error = "asset could not be fully read: " + path;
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
  if (!resolveEnvironment()) {
    result.error = "assets are unavailable: no AAssetManager (JNI_OnLoad never ran?)";
    return result;
  }
  try {
    // The extraction cache owns the temp-file, fsync and rename rules; this function
    // used to copy the bytes itself, straight into the final name, so a reader could
    // open a half-written dictionary and the only reuse check was the byte count in
    // the file name.
    result.path = materializedAssets()->pathFor(path);
    result.ok = true;
  } catch (const TextException& error) {
    result.error = std::string(error.what()) + " (" + path + ")";
  }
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
