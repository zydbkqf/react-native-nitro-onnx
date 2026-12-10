#import <Foundation/Foundation.h>

#include <string>

#include "platform/TextResource.hpp"

namespace nitro::onnx::text::platform {

namespace {

ReadResult readFileUrl(NSURL* url) {
  ReadResult result;
  if (url == nil) {
    result.error = "resource not found in the app bundle";
    return result;
  }
  NSData* data = [NSData dataWithContentsOfURL:url];
  if (data == nil) {
    result.error = "resource could not be read";
    return result;
  }
  result.bytes.assign(static_cast<const char*>(data.bytes), data.length);
  result.ok = true;
  return result;
}

}  // namespace

ReadResult readAppResource(const std::string& path) {
  NSString* name = [NSString stringWithUTF8String:path.c_str()];
  if (name == nil) {
    ReadResult result;
    result.error = "resource path is not valid UTF-8";
    return result;
  }
  // `ofType:nil` takes `name` as the complete file name, extension included,
  // which matches how callers write paths ("tokenizer.json", "models/x.json").
  NSURL* url = [[NSBundle mainBundle] URLForResource:name withExtension:nil];
  return readFileUrl(url);
}

PathResult resolveAppResourcePath(const std::string& path) {
  PathResult result;
  NSString* name = [NSString stringWithUTF8String:path.c_str()];
  if (name == nil) {
    result.error = "resource path is not valid UTF-8";
    return result;
  }
  // Sub-paths ("jieba/jieba.dict.utf8") are not addressable through
  // URLForResource: the bundle's resource directory is the join point instead.
  NSString* resolved = [[[NSBundle mainBundle] resourcePath] stringByAppendingPathComponent:name];
  if (![[NSFileManager defaultManager] fileExistsAtPath:resolved]) {
    result.error = "resource not found in the app bundle: " + path;
    return result;
  }
  result.path = resolved.UTF8String;
  result.ok = true;
  return result;
}

ReadResult readAbsoluteFile(const std::string& path) {
  NSString* name = [NSString stringWithUTF8String:path.c_str()];
  if (name == nil) {
    ReadResult result;
    result.error = "path is not valid UTF-8";
    return result;
  }
  return readFileUrl([NSURL fileURLWithPath:name]);
}

}  // namespace nitro::onnx::text::platform
