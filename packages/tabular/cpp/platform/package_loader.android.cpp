// Android platform leaf. Packaged assets are reached through an AAssetManager
// resolved from Application#getAssets() (see android_environment.*). The model
// session is built from bytes, so an APK asset is read straight into memory;
// the session-private MaterializedDir stages an immutable copy only for an
// absolute (writable) package, to close the TOCTOU window (§5.3 / §5.4).
//
//   - absolute: filesystem directory, the M1 reference path used by host tests.
//   - asset / bundle / resource: APK assets under the package sub-path. Android
//     has one asset root, so the three spellings resolve to the same reader.

#include <android/asset_manager.h>
#include <jni.h>

#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

#include "TabularErrors.hpp"
#include "package/assembler.hpp"
#include "package/path_safety.hpp"
#include "platform/absolute_file.hpp"
#include "platform/android_environment.hpp"
#include "platform/cache_root.hpp"
#include "platform/materialized_dir.hpp"
#include "platform/package_loader.hpp"

namespace nitro::onnx::tabular::platform {

namespace {

// Adapter over java.util.Calendar / TimeZone for the configured IANA zone. The
// zone is resolved from the package id only; the device default timezone is
// never read. The TimeZone and Calendar class refs are cached per session; the
// Calendar instance itself is rebuilt per conversion call.
class AndroidTimezoneProvider : public engine::ITimezoneProvider {
  JavaVM* vm_;
  jobject tzGlobal_ = nullptr;
  jclass calClass_ = nullptr;
  jmethodID getInstance_ = nullptr;
  jmethodID setTimeInMillis_ = nullptr;
  jmethodID calendarGet_ = nullptr;
  jmethodID calendarSet_ = nullptr;
  jmethodID getTimeMillis_ = nullptr;

  JNIEnv* attachEnv() const {
    JNIEnv* env = nullptr;
    if (vm_->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) {
      if (vm_->AttachCurrentThreadAsDaemon(const_cast<JNIEnv**>(&env), nullptr) != JNI_OK) {
        return nullptr;
      }
    }
    return env;
  }

 public:
  AndroidTimezoneProvider(JavaVM* vm, JNIEnv* env, jobject tz) : vm_(vm) {
    tzGlobal_ = env->NewGlobalRef(tz);
    jclass localCal = env->FindClass("java/util/Calendar");
    calClass_ = static_cast<jclass>(env->NewGlobalRef(localCal));
    env->DeleteLocalRef(localCal);
    getInstance_ = env->GetStaticMethodID(calClass_, "getInstance",
        "(Ljava/util/TimeZone;)Ljava/util/Calendar;");
    setTimeInMillis_ = env->GetMethodID(calClass_, "setTimeInMillis", "(J)V");
    calendarGet_ = env->GetMethodID(calClass_, "get", "(I)I");
    calendarSet_ = env->GetMethodID(calClass_, "set", "(IIIIII)V");
    getTimeMillis_ = env->GetMethodID(calClass_, "getTimeInMillis", "()J");
  }

  ~AndroidTimezoneProvider() override {
    JNIEnv* env = attachEnv();
    if (env) {
      if (tzGlobal_) env->DeleteGlobalRef(tzGlobal_);
      if (calClass_) env->DeleteGlobalRef(calClass_);
    }
  }

  engine::LocalCivil toLocalCivil(long long epochSec) const override {
    JNIEnv* env = attachEnv();
    if (env == nullptr) return engine::LocalCivil{0, 0, 0};
    jobject cal = env->CallStaticObjectMethod(calClass_, getInstance_, tzGlobal_);
    if (env->ExceptionCheck() || cal == nullptr) {
      env->ExceptionClear();
      return engine::LocalCivil{0, 0, 0};
    }
    env->CallVoidMethod(cal, setTimeInMillis_, static_cast<jlong>(epochSec) * 1000LL);
    // Calendar.YEAR=1, MONTH=2 (0-based), DAY_OF_MONTH=5.
    const int year = env->CallIntMethod(cal, calendarGet_, 1);
    const int month = env->CallIntMethod(cal, calendarGet_, 2) + 1;
    const int day = env->CallIntMethod(cal, calendarGet_, 5);
    env->DeleteLocalRef(cal);
    return engine::LocalCivil{year, month, day};
  }

  // Conservative reverse lookup: the Calendar maps the components to one
  // instant. DST ambiguity / nonexistent-time detection is a later slice
  // (§5.6 #112).
  engine::LocalTimeCandidates resolveLocalTime(const engine::CivilDateTime& local) const override {
    engine::LocalTimeCandidates candidates{};
    JNIEnv* env = attachEnv();
    if (env == nullptr) {
      candidates.resolution = engine::LocalTimeResolution::Unique;
      candidates.count = 1;
      return candidates;
    }
    jobject cal = env->CallStaticObjectMethod(calClass_, getInstance_, tzGlobal_);
    if (env->ExceptionCheck() || cal == nullptr) {
      env->ExceptionClear();
      candidates.resolution = engine::LocalTimeResolution::Unique;
      candidates.count = 1;
      return candidates;
    }
    // Calendar.set(year, month 0-based, day, hour, minute, second).
    env->CallVoidMethod(cal, calendarSet_, local.year, local.month - 1, local.day,
                        local.hour, local.minute, local.second);
    const jlong millis = env->CallLongMethod(cal, getTimeMillis_);
    env->DeleteLocalRef(cal);
    candidates.resolution = engine::LocalTimeResolution::Unique;
    candidates.epochSeconds[0] = static_cast<int64_t>(millis / 1000LL);
    candidates.count = 1;
    return candidates;
  }
};

}  // namespace

std::shared_ptr<engine::ITimezoneProvider> makeTimezoneProvider(const std::string& ianaId) {
  auto* vm = static_cast<JavaVM*>(androidJavaVm());
  if (vm == nullptr) return nullptr;

  JNIEnv* env = nullptr;
  if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) {
    if (vm->AttachCurrentThreadAsDaemon(reinterpret_cast<JNIEnv**>(&env), nullptr) != JNI_OK) {
      return nullptr;
    }
  }

  jclass tzClass = env->FindClass("java/util/TimeZone");
  if (tzClass == nullptr) return nullptr;
  jmethodID getTimeZone = env->GetStaticMethodID(tzClass, "getTimeZone",
      "(Ljava/lang/String;)Ljava/util/TimeZone;");
  jstring id = env->NewStringUTF(ianaId.c_str());
  jobject tz = env->CallStaticObjectMethod(tzClass, getTimeZone, id);
  env->DeleteLocalRef(id);
  env->DeleteLocalRef(tzClass);
  if (env->ExceptionCheck() || tz == nullptr) {
    env->ExceptionClear();
    return nullptr;
  }
  auto provider = std::make_shared<AndroidTimezoneProvider>(vm, env, tz);
  env->DeleteLocalRef(tz);
  return provider;
}

std::string writableCacheRoot() {
  const std::string root = androidCacheDirectory();
  if (root.empty()) {
    throw TabularException(TabularErrorCode::ModelLoadFailed, "no writable cache root");
  }
  return root;
}

namespace {

// Reads one APK asset identified by its full asset path (package root joined with
// the sanitized package-relative name). A missing asset reports ASSET_MISSING; a
// short / interrupted read reports MODEL_LOAD_FAILED.
std::string readAssetBytes(AAssetManager* manager, const std::string& assetPath, const std::string& what) {
  AAsset* asset = AAssetManager_open(manager, assetPath.c_str(), AASSET_MODE_BUFFER);
  if (asset == nullptr) {
    throw TabularException(TabularErrorCode::AssetMissing, "APK asset not found: " + assetPath);
  }

  const off_t length = AAsset_getLength(asset);
  if (length < 0) {
    AAsset_close(asset);
    throw TabularException(TabularErrorCode::ModelLoadFailed, "cannot size APK asset " + assetPath);
  }

  std::string bytes;
  bytes.resize(static_cast<size_t>(length));
  std::size_t total = 0;
  while (total < static_cast<std::size_t>(length)) {
    const int read = AAsset_read(asset, &bytes[total], static_cast<size_t>(length) - total);
    if (read < 0) {
      AAsset_close(asset);
      throw TabularException(TabularErrorCode::ModelLoadFailed, "failed to read APK asset " + what);
    }
    total += static_cast<std::size_t>(read);
  }
  AAsset_close(asset);
  return bytes;
}

}  // namespace

LoadedPackage loadPackage(const std::string& modelPath, const std::string& modelBase,
                          const std::optional<std::string>& provider,
                          const std::optional<std::string>& schemaSourcePath) {
  auto dir = MaterializedDir::create(writableCacheRoot());

  std::optional<package::ExternalSchema> externalSchema;
  if (schemaSourcePath.has_value() && !schemaSourcePath->empty()) {
    externalSchema = package::ExternalSchema{
        readAbsoluteFile(*schemaSourcePath, "schemaSource")};
  }

  if (modelBase == "absolute") {
    std::error_code ec;
    if (!std::filesystem::is_directory(modelPath, ec)) {
      throw TabularException(TabularErrorCode::AssetMissing,
                             "model package directory not found: " + modelPath);
    }

    // Writable external directory: stage an immutable session copy per asset
    // before verification (§5.4 TOCTOU).
    package::PackageReader reader = [modelPath, dir](const std::string& relPath) {
      package::requireSafePackagePath(relPath);
      const std::string contained = requireContainedPath(modelPath, relPath);
      const std::string bytes = readAbsoluteFile(contained, relPath);
      dir->materialize(relPath, bytes);
      return bytes;
    };
    auto result = package::assemble(reader, externalSchema, provider);
    attachTimezoneProvider(result);
    result.model.materializedDir = dir;
    return result;
  }

  if (modelBase == "asset" || modelBase == "bundle" || modelBase == "resource") {
    AAssetManager* manager = androidAssetManager();
    if (manager == nullptr) {
      throw TabularException(TabularErrorCode::ConfigInvalid,
                             "android asset source needs an AAssetManager (JNI_OnLoad never ran?)");
    }

    // APK assets are packaged read-only: the byte snapshot is the verified
    // copy, so no on-disk staging is needed on this path.
    package::PackageReader reader = [manager, modelPath](const std::string& relPath) {
      package::requireSafePackagePath(relPath);
      const std::string assetPath = joinRoot(modelPath, relPath);
      return readAssetBytes(manager, assetPath, relPath);
    };
    auto result = package::assemble(reader, externalSchema, provider);
    attachTimezoneProvider(result);
    result.model.materializedDir = dir;
    return result;
  }

  throw TabularException(TabularErrorCode::ConfigInvalid, "unknown model base '" + modelBase + "'");
}

}  // namespace nitro::onnx::tabular::platform
