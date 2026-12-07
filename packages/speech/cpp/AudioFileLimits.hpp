// ------------------------------------------------------------------------------
// AudioFileLimits.hpp
// Bridges the JS-facing `AudioReadLimits` struct (nitrogen generated) to the
// plain-language `ReadLimits` used by the reader and the engines, so neither the
// reader nor the engines has to depend on generated Nitro headers.
// ------------------------------------------------------------------------------
#pragma once

#include <cmath>
#include <cstddef>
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
    // NaN would pass a `< 0` test and then be cast to size_t, so both bounds are
    // validated as finite before any conversion.
    if (!std::isfinite(*bytes) || *bytes < 0) {
      throw std::runtime_error("maxFileBytes must be a finite, non-negative number");
    }
    if (*bytes > static_cast<double>(SIZE_MAX)) {
      throw std::runtime_error("maxFileBytes is too large");
    }
    resolved.maxFileBytes = static_cast<std::size_t>(*bytes);
  }
  if (const auto seconds = limits->maxDurationSeconds; seconds.has_value()) {
    if (!std::isfinite(*seconds)) {
      throw std::runtime_error("maxDurationSeconds must be finite");
    }
    resolved.maxDurationSeconds = *seconds;
  }
  return resolved;
}

}  // namespace margelo::nitro::onnx::speech
