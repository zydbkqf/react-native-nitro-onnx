#include "platform/ModelBytes.hpp"

#include <cstdlib>
#include <cstring>

#include "TextErrors.hpp"
#include "TextResource.hpp"

namespace nitro::onnx::text::platform {

namespace {

// A relative profiling prefix is a bare file-name fragment, not a subpath:
// no directory separators, and not a "." / ".." segment. Absolute prefixes
// (leading '/') pass through untouched; the caller owns that path. No parent
// directory is created - the trace lives under the writable root.
bool isValidRelativeProfilingPrefix(const std::string& name) {
  if (name.empty() || name == "." || name == "..") {
    return false;
  }
  for (const char c : name) {
    if (c == '/' || c == '\\') {
      return false;
    }
  }
  return true;
}

}  // namespace

#if !defined(__ANDROID__) && !defined(__APPLE__)
std::string writableTempRoot() {
  const char* tmp = std::getenv("TMPDIR");
  if (tmp == nullptr || tmp[0] == '\0') {
    return "/tmp";
  }
  return tmp;
}
#endif

ResolvedProfilingPrefix resolveProfilingPrefix(const std::optional<std::string>& name) {
  if (!name.has_value() || name->empty()) {
    return {};
  }
  if (name->front() == '/') {
    return {*name, false};
  }
  if (!isValidRelativeProfilingPrefix(*name)) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "profiling prefix must be a bare file name, not a relative path: " + *name);
  }
  const std::string root = writableTempRoot();
  if (root.empty()) {
    // A prefix was requested but no writable root exists: profiling stays off,
    // reported as unavailable rather than as a plain "disabled" request.
    return {std::nullopt, true};
  }
  return {root + "/" + *name, false};
}

std::string readModelBytes(const ModelPath& path) {
  ReadResult result;
  switch (path.base) {
    case ModelPathBase::RESOURCE:
    case ModelPathBase::BUNDLE:
      result = readAppResource(path.path);
      break;
    case ModelPathBase::ASSET:
#if defined(__ANDROID__)
      result = readAppResource(path.path);
#else
      throw TextException(TextErrorCode::ConfigInvalid, "base 'asset' is Android-only");
#endif
      break;
    case ModelPathBase::ABSOLUTE:
      result = readAbsoluteFile(path.path);
      break;
  }
  if (!result.ok) {
    throw TextException(TextErrorCode::ModelLoadFailed, result.error);
  }
  return std::move(result.bytes);
}

std::string resolveModelPath(const ModelPath& path, const char* what) {
  if (path.base == ModelPathBase::ABSOLUTE) {
    return path.path;
  }
  const PathResult result = resolveAppResourcePath(path.path);
  if (!result.ok) {
    throw TextException(TextErrorCode::ConfigInvalid, std::string(what) + ": " + result.error);
  }
  return result.path;
}

}  // namespace nitro::onnx::text::platform
