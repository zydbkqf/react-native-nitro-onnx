#import <Foundation/Foundation.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "nitro_onnx/vision/vision_resource.hpp"

namespace nitro_onnx::vision::platform {

namespace {

bool isAbsolutePath(const std::string& path) {
  return !path.empty() && path[0] == '/';
}

std::vector<std::uint8_t> readData(NSData* data, const std::string& path) {
  if (data == nil || data.length == 0) {
    throw std::runtime_error("cannot open resource: " + path);
  }
  std::vector<std::uint8_t> bytes(static_cast<std::size_t>(data.length));
  std::memcpy(bytes.data(), data.bytes, bytes.size());
  return bytes;
}

}  // namespace

std::vector<std::uint8_t> readAppResource(const std::string& path) {
  if (path.empty()) {
    throw std::runtime_error("resource path is empty");
  }
  NSString* name = [NSString stringWithUTF8String:path.c_str()];
  if (name == nil) {
    throw std::runtime_error("resource path is not valid UTF-8");
  }
  NSString* resolved = name;
  if (!isAbsolutePath(path)) {
    // Sub-paths are joined onto the bundle resource directory; URLForResource:
    // does not address nested directories.
    resolved = [[NSBundle mainBundle].resourcePath stringByAppendingPathComponent:name];
  }
  NSData* data = [NSData dataWithContentsOfFile:resolved];
  return readData(data, path);
}

std::string writableTempRoot() {
  NSString* tmp = NSTemporaryDirectory();
  if (tmp == nil || tmp.UTF8String == nullptr || tmp.UTF8String[0] == '\0') {
    return {};
  }
  return tmp.UTF8String;
}

}  // namespace nitro_onnx::vision::platform
