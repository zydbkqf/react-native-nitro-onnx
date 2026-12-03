#include "NitroOnnxSession.hpp"

#include <NitroModules/ArrayBuffer.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "SessionObject.hpp"
#include "nitro_onnx/core/ep.hpp"
#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/session_options.hpp"

#ifndef NITRO_ONNX_SESSION_VERSION
#define NITRO_ONNX_SESSION_VERSION "0.0.0"
#endif

namespace margelo::nitro::onnx::vision {

namespace {

namespace core = nitro_onnx::core;
using core::Optimization;
using core::Session;
using core::SessionOptions;

Optimization toCoreOptimization(OptimizationLevel level) {
  switch (level) {
    case OptimizationLevel::DISABLED:
      return Optimization::Disabled;
    case OptimizationLevel::BASIC:
      return Optimization::Basic;
    case OptimizationLevel::EXTENDED:
      return Optimization::Extended;
    case OptimizationLevel::ALL:
      return Optimization::All;
  }
  throw std::invalid_argument("Unknown optimization level");
}

int toThreadCount(double value, const char* name) {
  // A JS number is an IEEE double, so it can be NaN, infinite, fractional or
  // outside int's range; none of those may reach static_cast<int>.
  if (!std::isfinite(value) || value < 0.0 ||
      value > static_cast<double>(std::numeric_limits<int>::max()) ||
      value != std::trunc(value)) {
    throw std::invalid_argument(std::string(name) + " must be a non-negative integer");
  }
  return static_cast<int>(value);
}

SessionOptions toCoreOptions(const std::optional<SessionConfig>& config) {
  SessionOptions options;
  if (!config.has_value()) {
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
  for (const auto& preference : config->executionProviders.value_or(
           std::vector<EpPreference>{})) {
    core::EpPreference native;
    native.name = preference.name;
    native.required = preference.required.value_or(false);
    for (const auto& option : preference.options.value_or(std::vector<ProviderOption>{})) {
      native.options.push_back(core::ProviderOption{option.key, option.value});
    }
    options.executionProviders.push_back(std::move(native));
  }
  return options;
}

std::shared_ptr<HybridSessionSpec> wrapSession(Session session) {
  // Held behind a shared_ptr so the native handle can outlive the JS object.
  auto owned = std::make_shared<Session>(std::move(session));
  auto object = std::make_shared<SessionObject>(std::move(owned));
  return std::shared_ptr<HybridSessionSpec>(object);
}

ProviderInfo toJsProvider(const core::ProviderInfo& info) {
  return ProviderInfo{info.name, info.vendor, info.device, info.available, info.reason};
}

}  // namespace

std::string NitroOnnxSession::getVersion() {
  return NITRO_ONNX_SESSION_VERSION;
}

std::shared_ptr<Promise<std::shared_ptr<HybridSessionSpec>>> NitroOnnxSession::createSession(
    const std::string& modelPath, const std::optional<SessionConfig>& config) {
  // Option validation is pure argument checking and stays on the JS thread so
  // a bad config rejects without occupying a pool thread. Parsing does not.
  SessionOptions options = toCoreOptions(config);
  return Promise<std::shared_ptr<HybridSessionSpec>>::async(
      [path = modelPath, options = std::move(options)]() {
        return wrapSession(Session(path, options));
      });
}

std::shared_ptr<Promise<std::shared_ptr<HybridSessionSpec>>>
NitroOnnxSession::createSessionFromBytes(const std::shared_ptr<ArrayBuffer>& bytes,
                                         const std::optional<SessionConfig>& config) {
  SessionOptions options = toCoreOptions(config);
  // The caller's buffer may be JS-backed: read it once, here, on the thread
  // that is allowed to touch it. ONNX Runtime only needs the bytes during
  // construction, so nothing has to outlive this function.
  std::vector<uint8_t> model(bytes->size());
  if (!model.empty()) {
    std::memcpy(model.data(), bytes->data(), model.size());
  }
  return Promise<std::shared_ptr<HybridSessionSpec>>::async(
      [model = std::move(model), options = std::move(options)]() {
        return wrapSession(Session(model.data(), model.size(), options));
      });
}

std::shared_ptr<Promise<std::vector<ProviderInfo>>> NitroOnnxSession::listProviders() {
  return Promise<std::vector<ProviderInfo>>::async([]() {
    std::vector<ProviderInfo> result;
    for (const auto& info : core::listProviders()) {
      result.push_back(toJsProvider(info));
    }
    return result;
  });
}

}  // namespace margelo::nitro::onnx::vision
