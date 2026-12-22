#pragma once

#include <string>

namespace nitro::onnx::tabular::platform {

// Reads the whole file at an absolute path into a string of raw bytes. A file
// that cannot be opened reports ASSET_MISSING; a short / interrupted read
// reports MODEL_LOAD_FAILED. The caller has already resolved and sanitized the
// path, so no root escape check repeats here.
std::string readAbsoluteFile(const std::string& absPath, const std::string& what);

// Joins an already-resolved package root and a sanitized package-relative name.
// The relative name has passed `requireSafePackagePath`; this only builds the
// path string.
std::string joinRoot(const std::string& root, const std::string& relPath);

}  // namespace nitro::onnx::tabular::platform
