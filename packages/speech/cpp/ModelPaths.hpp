// ------------------------------------------------------------------------------
// ModelPaths.hpp
// Path plumbing between Nitro configs (std::string, empty = "not set") and the
// sherpa-onnx C config structs (const char*, where an empty string is still a
// string that the model loader may try to open).
// ------------------------------------------------------------------------------
#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>

namespace margelo::nitro::onnx::speech {

/** Reject a required string that was left unset. */
inline void requireNonEmpty(const std::string& value, const char* what) {
  if (value.empty()) {
    throw std::invalid_argument(std::string(what) + " must not be empty");
  }
}

/**
 * Reject a missing model file before handing its path to the sherpa-onnx C API.
 *
 * `is_regular_file`, not `exists()`: an empty optional field resolves back to the
 * model directory (see `joinPath`), and a directory would pass `exists()`.
 */
inline void requireRegularFile(const std::string& path, const char* what) {
  if (path.empty() || !std::filesystem::is_regular_file(path)) {
    throw std::invalid_argument(std::string(what) + " not found: " + path);
  }
}

/**
 * Resolve an *optional* model file name against the model directory.
 *
 * Never build "modelDir + empty" yourself: the usual `joinPath(dir, "")` returns
 * `dir` itself, which sherpa-onnx happily accepts as a provided path and then
 * fails the existence check with a message pointing at the directory
 * ("CED model file '<modelDir>' does not exist" is what the AudioTagging CED
 * slot produced). So an empty name must short-circuit to an empty string, which
 * every caller then turns into nullptr with `cPathOrNull()`.
 */
inline std::string optionalModelPath(const std::string& modelDir, const std::string& fileName) {
  if (fileName.empty()) {
    return std::string();
  }
  if (fileName.front() == '/') {
    return fileName;
  }
  if (modelDir.empty()) {
    return fileName;
  }
  if (modelDir.back() == '/') {
    return modelDir + fileName;
  }
  return modelDir + "/" + fileName;
}

/**
 * Convert a resolved path into the `const char*` a sherpa-onnx config expects.
 *
 * One documented exception in this codebase: the VoxLock `voice_sample` slot
 * treats "" as "no file, use the input audio", so SpeechEnhancementEngine passes
 * the empty std::string through there instead of nullptr.
 *
 * The C API has no "field not set" sentinel for string members: several
 * validators branch on `.empty()` on the *C++* side only after the caller's
 * string has already been interpreted as a real path, and model loaders key
 * "which model family am I" off `if (!field.empty())`. Passing nullptr for
 * "not configured" is the only portable way to say "unset" - passing "" means
 * "an empty path", which is not the same thing.
 */
inline const char* cPathOrNull(const std::string& path) {
  return path.empty() ? nullptr : path.c_str();
}

}  // namespace margelo::nitro::onnx::speech
