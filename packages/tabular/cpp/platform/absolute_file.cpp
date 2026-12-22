#include "platform/absolute_file.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>

#include "TabularErrors.hpp"
#include "package/path_safety.hpp"

namespace nitro::onnx::tabular::platform {

std::string readAbsoluteFile(const std::string& absPath, const std::string& what) {
  std::ifstream stream(absPath, std::ios::binary);
  if (!stream) {
    throw TabularException(TabularErrorCode::AssetMissing, what + " not found: " + absPath);
  }
  std::ostringstream buffer;
  buffer << stream.rdbuf();
  if (stream.bad()) {
    throw TabularException(TabularErrorCode::ModelLoadFailed, "failed to read " + what + ": " + absPath);
  }
  return buffer.str();
}

std::string joinRoot(const std::string& root, const std::string& relPath) {
  if (root.empty()) return relPath;
  if (root.back() == '/') return root + relPath;
  return root + "/" + relPath;
}

std::string requireContainedPath(const std::string& root, const std::string& relPath) {
  std::error_code ec;
  const std::filesystem::path rootCanon = std::filesystem::canonical(root, ec);
  if (ec) {
    throw TabularException(TabularErrorCode::AssetMissing, "package root not found: " + root);
  }
  const std::filesystem::path childCanon =
      std::filesystem::canonical(joinRoot(root, relPath), ec);
  if (ec) {
    throw TabularException(TabularErrorCode::AssetMissing, "package file not found: " + relPath);
  }
  if (!package::isWithinRoot(rootCanon.string(), childCanon.string())) {
    throw TabularException(TabularErrorCode::AssetPathEscape,
                           "package file \"" + relPath + "\" escapes the package root via symlink");
  }
  return childCanon.string();
}

}  // namespace nitro::onnx::tabular::platform
