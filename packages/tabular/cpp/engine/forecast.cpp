#include "engine/forecast.hpp"

#include "TabularErrors.hpp"

namespace nitro::onnx::tabular::engine {

std::vector<std::size_t> forecastingWindowStarts(const std::size_t T, const std::size_t L,
                                                const std::size_t stride) {
  if (L == 0 || stride == 0) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "forecasting windowLength and stride must be positive");
  }
  if (T < L) {
    throw TabularException(TabularErrorCode::SeriesTooShort,
                           "sequence of " + std::to_string(T) + " rows is shorter than the "
                           "history window of " + std::to_string(L));
  }
  std::vector<std::size_t> starts;
  for (std::size_t start = 0; start + L <= T; start += stride) {
    starts.push_back(start);
  }
  return starts;
}

std::vector<std::size_t> forecastingPassthroughStarts(const std::size_t T, const std::size_t L) {
  if (L == 0) {
    throw TabularException(TabularErrorCode::ConfigInvalid,
                           "forecasting windowLength must be positive");
  }
  if (T == 0 || T % L != 0) {
    throw TabularException(TabularErrorCode::SeriesShapeInvalid,
                           "passthrough sequence of " + std::to_string(T) +
                               " rows is not a multiple of the history window of " +
                               std::to_string(L));
  }
  std::vector<std::size_t> starts;
  const std::size_t windows = T / L;
  starts.reserve(windows);
  for (std::size_t i = 0; i < windows; ++i) starts.push_back(i * L);
  return starts;
}

}  // namespace nitro::onnx::tabular::engine
