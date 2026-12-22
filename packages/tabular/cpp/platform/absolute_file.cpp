#include "platform/absolute_file.hpp"

#include <fstream>
#include <sstream>
#include <system_error>

#include "TabularErrors.hpp"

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

}  // namespace nitro::onnx::tabular::platform
