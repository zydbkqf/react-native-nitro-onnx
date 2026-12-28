#include "platform/ModelBytes.hpp"

#include <cstdlib>
#include <cstring>

#include "TextErrors.hpp"
#include "TextResource.hpp"

namespace nitro::onnx::text::platform {

#if !defined(__ANDROID__) && !defined(__APPLE__)
std::string writableTempRoot() {
  const char* tmp = std::getenv("TMPDIR");
  if (tmp == nullptr || tmp[0] == '\0') {
    return "/tmp";
  }
  return tmp;
}
#endif

std::optional<std::string> resolveProfilingPrefix(const std::optional<std::string>& name) {
  if (!name.has_value() || name->empty()) {
    return std::nullopt;
  }
  if (name->front() == '/') {
    return *name;
  }
  const std::string root = writableTempRoot();
  if (root.empty()) {
    return std::nullopt;
  }
  return root + "/" + *name;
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
