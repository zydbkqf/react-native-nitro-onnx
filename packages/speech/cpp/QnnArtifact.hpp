// ------------------------------------------------------------------------------
// QnnArtifact.hpp
// QNN model artifact classification and native-vs-EP routing decision.
// ------------------------------------------------------------------------------
#pragma once

#include <cctype>
#include <string>
#include <vector>

namespace margelo::nitro::onnx::speech {

enum class QnnArtifactKind { Onnx, ContextBin, ModelSo, Unknown };

inline QnnArtifactKind classifyQnnArtifactByExtension(const std::string& fileName) {
  auto suffix = [&](size_t length) {
    std::string value = fileName.size() >= length
        ? fileName.substr(fileName.size() - length)
        : std::string();
    for (char& ch : value) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return value;
  };

  if (suffix(5) == ".onnx") {
    return QnnArtifactKind::Onnx;
  }
  if (suffix(4) == ".bin") {
    return QnnArtifactKind::ContextBin;
  }
  if (suffix(3) == ".so") {
    return QnnArtifactKind::ModelSo;
  }
  return QnnArtifactKind::Unknown;
}

/**
 * True when the file list carries a native QNN artifact (context binary or model
 * shared library). Empty model slots are skipped: one load combines every model
 * family's slots, most of which are unset, and an unset slot must not decide the
 * backend. An unrecognized non-empty extension is not treated as a native
 * artifact.
 */
inline bool hasNativeQnnArtifact(const std::vector<std::string>& files) {
  for (const auto& file : files) {
    if (file.empty()) {
      continue;
    }
    const auto kind = classifyQnnArtifactByExtension(file);
    if (kind == QnnArtifactKind::ContextBin || kind == QnnArtifactKind::ModelSo) {
      return true;
    }
  }
  return false;
}

/**
 * Shared artifact kind of a file list for backend routing. Empty slots are
 * skipped. `mixed` is set true when the non-empty slots disagree on extension
 * (e.g. one `.onnx` and one `.bin`); the engine rejects such a list instead of
 * guessing a backend. When no slot is set, returns `Unknown` with `mixed` false.
 */
inline QnnArtifactKind classifyUniformQnnArtifact(const std::vector<std::string>& files,
                                                bool& mixed) {
  mixed = false;
  bool any = false;
  QnnArtifactKind first = QnnArtifactKind::Unknown;
  for (const auto& file : files) {
    if (file.empty()) {
      continue;
    }
    const auto kind = classifyQnnArtifactByExtension(file);
    if (!any) {
      first = kind;
      any = true;
    } else if (kind != first) {
      mixed = true;
    }
  }
  return first;
}

} // namespace margelo::nitro::onnx::speech
