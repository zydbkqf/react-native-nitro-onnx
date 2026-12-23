// Apple platform leaf (iOS / macOS): resolves the app-bundle model package
// directory and supplies a bundle reader. The bundle resource directory is the
// join point for package sub-paths (URLForResource: does not address nested
// directories), so the reader joins the bundle root with the sanitized
// package-relative name and reads the file bytes directly. §5.3 / §5.4 / §14.1.
//
// Android reaches packaged assets through an AAssetManager and lives in the
// sibling `.android.cpp` leaf; the POSIX host reference leaf is
// `package_loader.posix.cpp`.

#import <Foundation/Foundation.h>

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
#include "platform/cache_root.hpp"
#include "platform/materialized_dir.hpp"
#include "platform/package_loader.hpp"

namespace nitro::onnx::tabular::platform {

namespace {

// Adapter over the device's Gregorian calendar for the configured IANA zone.
// The zone is resolved from the package id only; the device default timezone is
// never read. A date outside the configured zone's available range still maps
// through the same calendar rule set.
class AppleTimezoneProvider : public engine::ITimezoneProvider {
  NSTimeZone* __strong tz_;

 public:
  explicit AppleTimezoneProvider(NSTimeZone* tz) : tz_(tz) {}
  engine::LocalCivil toLocalCivil(long long epochSec) const override {
    NSDate* date = [NSDate dateWithTimeIntervalSince1970:static_cast<NSTimeInterval>(epochSec)];
    NSCalendar* cal = [NSCalendar calendarWithIdentifier:NSCalendarIdentifierGregorian];
    cal.timeZone = tz_;
    const NSCalendarUnit units = NSCalendarUnitYear | NSCalendarUnitMonth | NSCalendarUnitDay;
    NSDateComponents* components = [cal components:units fromDate:date];
    return engine::LocalCivil{static_cast<int>(components.year),
                              static_cast<int>(components.month),
                              static_cast<int>(components.day)};
  }

  // Conservative reverse lookup: the system calendar maps the components to one
  // instant. DST ambiguity / nonexistent-time detection is a later slice
  // (§5.6 #112); here a non-representable component set reports Nonexistent.
  engine::LocalTimeCandidates resolveLocalTime(const engine::CivilDateTime& local) const override {
    NSCalendar* cal = [NSCalendar calendarWithIdentifier:NSCalendarIdentifierGregorian];
    cal.timeZone = tz_;
    NSDateComponents* comps = [[NSDateComponents alloc] init];
    comps.year = local.year;
    comps.month = local.month;
    comps.day = local.day;
    comps.hour = local.hour;
    comps.minute = local.minute;
    comps.second = local.second;
    NSDate* date = [cal dateFromComponents:comps];
    engine::LocalTimeCandidates candidates{};
    if (date == nil) {
      candidates.resolution = engine::LocalTimeResolution::Nonexistent;
      candidates.count = 0;
      return candidates;
    }
    candidates.resolution = engine::LocalTimeResolution::Unique;
    candidates.epochSeconds[0] = static_cast<int64_t>([date timeIntervalSince1970]);
    candidates.count = 1;
    return candidates;
  }
};

}  // namespace

std::shared_ptr<engine::ITimezoneProvider> makeTimezoneProvider(const std::string& ianaId) {
  NSString* name = [NSString stringWithUTF8String:ianaId.c_str()];
  if (name == nil) return nullptr;
  NSTimeZone* tz = [NSTimeZone timeZoneWithName:name];
  if (tz == nil) return nullptr;
  return std::make_shared<AppleTimezoneProvider>(tz);
}

std::string writableCacheRoot() {
  NSString* tmp = NSTemporaryDirectory();
  if (tmp == nil || tmp.UTF8String == nullptr || tmp.UTF8String[0] == '\0') {
    throw TabularException(TabularErrorCode::ModelLoadFailed, "no writable cache root");
  }
  return tmp.UTF8String;
}

namespace {

// Joins the main bundle's resource directory with the package sub-path and
// returns the absolute directory path. A trailing package sub-path such as
// "models/clf" is the model package root inside the bundle.
std::string bundleRoot(const std::string& sub) {
  NSString* resourcePath = [NSBundle mainBundle].resourcePath;
  if (sub.empty()) {
    return resourcePath.UTF8String;
  }
  NSString* name = [NSString stringWithUTF8String:sub.c_str()];
  if (name == nil) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "model package path is not valid UTF-8");
  }
  NSString* joined = [resourcePath stringByAppendingPathComponent:name];
  return joined.UTF8String;
}

std::string readFileBytes(const std::string& absPath, const std::string& what) {
  NSString* path = [NSString stringWithUTF8String:absPath.c_str()];
  if (path == nil) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "resource path is not valid UTF-8");
  }
  NSData* data = [NSData dataWithContentsOfFile:path];
  if (data == nil) {
    throw TabularException(TabularErrorCode::AssetMissing, what + " not found: " + absPath);
  }
  return std::string(static_cast<const char*>(data.bytes), data.length);
}

}  // namespace

LoadedPackage loadPackage(const std::string& modelPath, const std::string& modelBase,
                          const std::optional<std::string>& provider,
                          const std::optional<std::string>& schemaSourcePath) {
  std::string root;
  bool materialize = false;
  if (modelBase == "absolute") {
    std::error_code ec;
    if (!std::filesystem::is_directory(modelPath, ec)) {
      throw TabularException(TabularErrorCode::AssetMissing,
                             "model package directory not found: " + modelPath);
    }
    root = modelPath;
    // Writable external directory: stage an immutable session copy before
    // verification to close the TOCTOU window (§5.4).
    materialize = true;
  } else if (modelBase == "bundle" || modelBase == "resource") {
    root = bundleRoot(modelPath);
  } else if (modelBase == "asset") {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "base 'asset' is Android-only; use 'bundle' on Apple");
  } else {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "unknown model base '" + modelBase + "'");
  }

  auto dir = MaterializedDir::create(writableCacheRoot());

  std::optional<package::ExternalSchema> externalSchema;
  if (schemaSourcePath.has_value() && !schemaSourcePath->empty()) {
    externalSchema = package::ExternalSchema{
        readAbsoluteFile(*schemaSourcePath, "schemaSource")};
  }

  package::PackageReader reader = [root, dir, materialize](const std::string& relPath) {
    package::requireSafePackagePath(relPath);
    std::string absPath = joinRoot(root, relPath);
    if (materialize) absPath = requireContainedPath(root, relPath);
    const std::string bytes = readFileBytes(absPath, relPath);
    if (materialize) dir->materialize(relPath, bytes);
    return bytes;
  };

  auto result = package::assemble(reader, externalSchema, provider);
  attachTimezoneProvider(result);
  result.model.materializedDir = dir;
  return result;
}

}  // namespace nitro::onnx::tabular::platform
