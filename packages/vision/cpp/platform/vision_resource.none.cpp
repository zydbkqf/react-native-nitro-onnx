#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "nitro_onnx/vision/vision_resource.hpp"

namespace nitro_onnx::vision::platform {

std::string writableTempRoot() {
  const char* tmp = std::getenv("TMPDIR");
  if (tmp == nullptr || tmp[0] == '\0') {
    return "/tmp";
  }
  return tmp;
}

// Host / desktop builds: resources are opened from the filesystem by absolute
// path, same as the original read policy.
std::vector<std::uint8_t> readAppResource(const std::string& path) {
  if (path.empty()) {
    throw std::runtime_error("resource path is empty");
  }
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("cannot open file: " + path);
  }
  input.seekg(0, std::ios::end);
  const std::streamoff size = input.tellg();
  if (size <= 0) {
    throw std::runtime_error("file is empty: " + path);
  }
  input.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
  if (!input.read(reinterpret_cast<char*>(bytes.data()), size)) {
    throw std::runtime_error("cannot read file: " + path);
  }
  return bytes;
}

}  // namespace nitro_onnx::vision::platform
