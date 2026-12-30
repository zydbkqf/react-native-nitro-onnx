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

}  // namespace nitro::onnx::tabular::engine
