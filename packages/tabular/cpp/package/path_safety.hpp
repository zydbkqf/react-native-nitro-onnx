#pragma once

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>

#include "TabularErrors.hpp"

namespace nitro::onnx::tabular::package {

// Package-relative path rules (design §5.4). A path that escapes the root turns
// into a read outside the bundle on one platform and a silent miss on another,
// so it is rejected at parse time rather than at open time.
//
// Allowed: non-empty, POSIX `/` separators, no drive letter, no leading slash,
// no `.` or `..` segment, no backslash, no NUL / control character.
inline bool isSafePackagePath(std::string_view path) {
  if (path.empty()) return false;
  if (path.front() == '/') return false;
  if (path.find('\\') != std::string_view::npos) return false;
  if (path.size() >= 2 && std::isalpha(static_cast<unsigned char>(path[0])) && path[1] == ':') {
    return false;
  }
  std::size_t start = 0;
  while (true) {
    const std::size_t slash = path.find('/', start);
    const std::string_view segment =
        slash == std::string_view::npos ? path.substr(start) : path.substr(start, slash - start);
    if (segment.empty() || segment == "." || segment == "..") return false;
    for (const char c : segment) {
      if (static_cast<unsigned char>(c) < 0x20) return false;
    }
    if (slash == std::string_view::npos) break;
    start = slash + 1;
  }
  return true;
}

// `root` and `child` are already canonical absolute paths (symlinks resolved by
// the platform layer). True when `child` is the root itself or sits under it; a
// sibling that merely shares a prefix (`/root-other`) is rejected.
inline bool isWithinRoot(std::string_view root, std::string_view child) {
  if (root.empty() || child.empty()) return false;
  std::string rootNorm(root);
  if (rootNorm.back() != '/') rootNorm.push_back('/');
  const std::string_view rootView(rootNorm);
  if (child == rootView.substr(0, rootView.size() - 1)) return true;
  return child.size() >= rootView.size() &&
         child.compare(0, rootView.size(), rootView) == 0;
}

// A 64-char lowercase hex SHA-256, as recorded in the manifest.
inline bool isLowercaseSha256(std::string_view value) {
  if (value.size() != 64) return false;
  return std::all_of(value.begin(), value.end(), [](char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
  });
}

// Throws ASSET_PATH_ESCAPE with the offending path, for parse-time call sites.
inline void requireSafePackagePath(std::string_view path) {
  if (!isSafePackagePath(path)) {
    throw TabularException(TabularErrorCode::AssetPathEscape,
                           "illegal package path: \"" + std::string(path) + "\"");
  }
}

}  // namespace nitro::onnx::tabular::package
