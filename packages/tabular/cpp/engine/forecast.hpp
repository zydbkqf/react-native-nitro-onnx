#pragma once

#include <cstddef>
#include <vector>

namespace nitro::onnx::tabular::engine {

// §16.4 forecasting sliding-window slicing (inference-only; future labels are
// aligned on the export side and never enter the inference window).
//
// `T` = ordered position count, `L` = history length per window, `stride` =
// window slide step. Returns the sequence start index of every window in
// `[0, T - L]`; window `i` covers positions `[start, start + L)`. The returned
// count N is the batch axis the model runs over.
//
// Throws SERIES_TOO_SHORT when `T < L` (the sequence cannot form one window),
// and CONFIG_INVALID when L / stride are not positive (the schema already
// rejects zero/negative at load, this is the run-time backstop).
std::vector<std::size_t> forecastingWindowStarts(std::size_t T, std::size_t L,
                                                 std::size_t stride);

// Window count for the admission estimate only: arithmetic count without
// materializing the starts. Returns 0 when `T < L` (no window can form); the
// SERIES_TOO_SHORT rejection itself lives in `forecastingWindowStarts`.
inline std::size_t forecastingWindowCount(std::size_t T, std::size_t L,
                                          std::size_t stride) noexcept {
  if (L == 0 || stride == 0 || T < L) return 0;
  return (T - L) / stride + 1;
}

// True when the resolved time ordinals are non-decreasing (equal timestamps are
// allowed; a later row earlier than the previous one is rejected). Inference
// windows follow this order; the engine does not re-sort the series.
inline bool isNonDecreasingTime(std::size_t count, const long long* ordinals) noexcept {
  for (std::size_t i = 1; i < count; ++i) {
    if (ordinals[i] < ordinals[i - 1]) return false;
  }
  return true;
}

}  // namespace nitro::onnx::tabular::engine
