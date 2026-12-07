// ------------------------------------------------------------------------------
// AudioFileLimits.hpp
// Bridges the JS-facing `AudioReadLimits` struct (nitrogen generated) to the
// plain-language `ReadLimits` used by the reader and the engines, so neither the
// reader nor the engines has to depend on generated Nitro headers.
// ------------------------------------------------------------------------------
#pragma once

#include <optional>
#include <stdexcept>
#include <string>

#include "AudioFileReader.hpp"
#include "AudioReadLimits.hpp"

namespace margelo::nitro::onnx::speech {

/**
 * Resolves a limits object coming from JS. Fields left out keep the reader
 * defaults; both bounds treat 0 as "disabled", which is why only negative byte
 * counts are rejected here.
 */
inline ReadLimits resolveReadLimits(const std::optional<AudioReadLimits>& limits) {
  ReadLimits resolved;
  if (!limits.has_value()) {
    return resolved;
  }
  if (const auto bytes = limits->maxFileBytes; bytes.has_value()) {
    if (*bytes < 0) {
      throw std::runtime_error("maxFileBytes must not be negative");
    }
    resolved.maxFileBytes = static_cast<std::size_t>(*bytes);
  }
  if (const auto seconds = limits->maxDurationSeconds; seconds.has_value()) {
    resolved.maxDurationSeconds = *seconds;
  }
  return resolved;
}

}  // namespace margelo::nitro::onnx::speech
