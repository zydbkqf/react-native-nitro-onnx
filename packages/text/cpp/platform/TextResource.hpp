#pragma once

#include <memory>
#include <optional>
#include <string>

namespace nitro::onnx::text::assets {
class AssetSource;
}

namespace nitro::onnx::text::platform {

// Writable root for diagnostic session material. Apple tmp, Android cacheDir,
// POSIX system temp; empty when the platform cannot resolve one.
std::string writableTempRoot();

// Resolve a profiling trace prefix against the writable root. An absolute path
// passes through unchanged; a relative name is a bare file-name fragment joined
// under the root (no subdirectories, no "."/".." segments; no parent directory
// is created). An empty or absent name keeps profiling off. `unavailable`
// distinguishes "profiling was not requested" from "a prefix was requested but
// the platform could not resolve a writable root, so profiling was kept off".
// An illegal relative prefix throws ConfigInvalid rather than being spliced.
struct ResolvedProfilingPrefix {
  std::optional<std::string> path;
  bool unavailable = false;
};

ResolvedProfilingPrefix resolveProfilingPrefix(const std::optional<std::string>& name);


// Where a tokenizer.json's bytes come from, split by platform:
//   - an app-bundle resource (iOS NSBundle / Android assets)
//   - an absolute filesystem path (debugging, downloaded models, tests)
// The two entry points exist so the platform file is a leaf: everything above
// it only ever sees "bytes or an error string".
struct ReadResult {
  bool ok = false;
  std::string bytes;
  // Human-readable reason; the caller wraps it into CONFIG_INVALID.
  std::string error;
};

// Reads a resource shipped inside the app (iOS main bundle, Android assets).
ReadResult readAppResource(const std::string& path);

// Reads a file at an absolute path.
ReadResult readAbsoluteFile(const std::string& path);

// Resolves an app-bundle resource to a real file path. Only consumers that need
// a path rather than bytes use it (cppjieba opens dictionaries with ifstream).
struct PathResult {
  bool ok = false;
  std::string path;
  // Human-readable reason; the caller wraps it into CONFIG_INVALID.
  std::string error;
};

PathResult resolveAppResourcePath(const std::string& path);

#if defined(__ANDROID__)
// Android reaches assets through an AAssetManager that only JNI can produce.
// The JNI entry point hands the JavaVM over once; the platform file then
// resolves Application#getAssets() and Application#getCacheDir() lazily.
void initializeAndroid(void* javaVm);

// The two handles the asset layer needs, exposed here so the JNI lookup keeps
// living in this one file. Both return empty/null until initializeAndroid() ran
// and the environment resolved; a caller that needs them reports that as "no
// bundled assets" rather than failing inside a JNI call.
std::string cacheDirectory();
std::shared_ptr<const assets::AssetSource> appAssetSource();
#endif

}  // namespace nitro::onnx::text::platform
