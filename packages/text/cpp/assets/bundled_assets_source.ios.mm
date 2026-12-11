// iOS: the dictionaries are files inside NitroOnnxTextAssets.bundle, so nothing
// is copied and nothing is extracted - the bundle directory *is* the root a
// rooted resolver wants. Verification still runs once per path (the bundle is
// immutable for the life of a process), which is the trust boundary documented on
// RootedFileAssetResolver.
//
// The bundle keeps the package layout: `assets/assets-manifest.json` and
// `dict/...`, which is why the manifest lives one level down here while on
// Android it sits at the asset root.

#import <Foundation/Foundation.h>

#include <memory>
#include <string>

#include "TextErrors.hpp"
#include "assets/asset_resolver.hpp"
#include "assets/bundled_assets.hpp"

namespace nitro::onnx::text::assets {

namespace {

constexpr const char* kBundleName = "NitroOnnxTextAssets";
constexpr const char* kManifestWithinBundle = "assets/assets-manifest.json";

std::string toStd(NSString* value) {
  return value == nil ? std::string() : std::string(value.UTF8String ?: "");
}

// Resource bundles land in the app bundle for both static and dynamic pods; for a
// framework-hosted build the same name is also looked up next to the class.
NSBundle* assetBundle() {
  NSBundle* main = [NSBundle mainBundle];
  NSString* path = [main pathForResource:@(kBundleName) ofType:@"bundle"];
  if (path == nil) {
    path = [[NSBundle bundleForClass:NSClassFromString(@"NitroOnnxText")] pathForResource:@(kBundleName) ofType:@"bundle"];
  }
  return path == nil ? nil : [NSBundle bundleWithPath:path];
}

}  // namespace

BundledSource openBundledSource() {
  BundledSource source;
  @autoreleasepool {
    NSBundle* bundle = assetBundle();
    if (bundle == nil) {
      source.error = std::string(kBundleName) + ".bundle is not in the app (pod resource missing?)";
      return source;
    }
    NSString* root = bundle.resourcePath;
    if (root == nil) {
      source.error = "the asset bundle has no resource path";
      return source;
    }

    NSString* manifestPath = [root stringByAppendingPathComponent:@(kManifestWithinBundle)];
    NSData* data = [NSData dataWithContentsOfFile:manifestPath];
    if (data == nil) {
      source.error = std::string(kManifestWithinBundle) + " is not inside " + kBundleName + ".bundle";
      return source;
    }

    try {
      const std::string json(static_cast<const char*>(data.bytes), data.length);
      auto manifest = std::make_shared<const AssetManifest>(AssetManifest::parse(json, "assets-manifest.json"));
      auto resolver = std::make_shared<RootedFileAssetResolver>(*manifest, toStd(root));
      source.ok = true;
      source.manifest = manifest;
      source.resolver = std::move(resolver);
    } catch (const TextException& error) {
      source.error = error.what();
    }
  }
  return source;
}

}  // namespace nitro::onnx::text::assets