#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "SessionConfig.hpp"

#include "nitro_onnx/core/ep.hpp"
#include "nitro_onnx/core/session_options.hpp"
#include "nitro_onnx/vision/vision_resource.hpp"

namespace margelo::nitro::onnx::vision {

namespace session_config_detail {

inline nitro_onnx::core::Optimization toCoreOptimization(OptimizationLevel level) {
  switch (level) {
    case OptimizationLevel::DISABLED:
      return nitro_onnx::core::Optimization::Disabled;
    case OptimizationLevel::BASIC:
      return nitro_onnx::core::Optimization::Basic;
    case OptimizationLevel::EXTENDED:
      return nitro_onnx::core::Optimization::Extended;
    case OptimizationLevel::ALL:
      return nitro_onnx::core::Optimization::All;
  }
  throw std::invalid_argument("Unknown optimization level");
}

inline int toThreadCount(double value, const char* name) {
  // A JS number is an IEEE double, so it can be NaN, infinite, fractional or
  // outside int's range; none of those may reach static_cast<int>.
  if (!std::isfinite(value) || value < 0.0 ||
      value > static_cast<double>(std::numeric_limits<int>::max()) ||
      value != std::trunc(value)) {
    throw std::invalid_argument(std::string(name) + " must be a non-negative integer");
  }
  return static_cast<int>(value);
}

}  // namespace session_config_detail

inline nitro_onnx::core::SessionOptions toCoreOptions(
    const std::optional<SessionConfig>& config,
    const std::optional<std::string>& provider = std::nullopt) {
  using namespace session_config_detail;
  nitro_onnx::core::SessionOptions options;
  if (!config.has_value()) {
    if (provider.has_value() && !provider->empty()) {
      options.executionProviders.push_back(
          nitro_onnx::core::EpPreference{*provider, false, {}});
    }
    return options;
  }

  if (config->intraOpThreads.has_value()) {
    options.intraOpThreads = toThreadCount(*config->intraOpThreads, "intraOpThreads");
  }
  if (config->interOpThreads.has_value()) {
    options.interOpThreads = toThreadCount(*config->interOpThreads, "interOpThreads");
  }
  if (config->optimization.has_value()) {
    options.optimization = toCoreOptimization(*config->optimization);
  }
  const auto resolved = nitro_onnx::vision::platform::resolveProfilingPrefix(config->profilingFilePrefix);
  options.profilingFilePrefix = resolved.path;
  options.profilingPathUnavailable = resolved.unavailable;
  for (const auto& preference :
       config->executionProviders.value_or(std::vector<EpPreference>{})) {
    nitro_onnx::core::EpPreference native;
    native.name = preference.name;
    native.required = preference.required.value_or(false);
    for (const auto& option : preference.options.value_or(std::vector<ProviderOption>{})) {
      native.options.push_back(nitro_onnx::core::ProviderOption{option.key, option.value});
    }
    options.executionProviders.push_back(std::move(native));
  }
  if (provider.has_value() && !provider->empty() &&
      options.executionProviders.empty()) {
    // `provider` is the short form: one optional EP, CPU appended as fallback.
    // An explicit executionProviders list wins because it can carry options.
    options.executionProviders.push_back(
        nitro_onnx::core::EpPreference{*provider, false, {}});
  }
  return options;
}

}  // namespace margelo::nitro::onnx::vision
