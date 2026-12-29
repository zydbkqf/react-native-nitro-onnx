#include "SessionFactory.hpp"

#include "TextErrors.hpp"
#include "model/CoreErrorMapping.hpp"
#include "base/ort_error_text.hpp"
#include "platform/ModelBytes.hpp"
#include "platform/TextResource.hpp"

#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/session_options.hpp"
#include "nitro_onnx/session/serialized_session.hpp"

namespace nitro::onnx::text {

namespace core = ::nitro_onnx::core;
namespace ns = ::nitro_onnx::session;


namespace {

// Builds the core session options from the model config. An empty EP list keeps
// the core default: CPU only. Thread counts of 0 keep the ORT default; the
// config layer has already rejected negative or fractional values.
core::SessionOptions sessionOptionsFromConfig(const ModelConfig& config) {
  core::SessionOptions options;
  options.executionProviders = config.executionProviders;
  options.intraOpThreads = config.intraOpThreads;
  options.interOpThreads = config.interOpThreads;
  const auto resolved = platform::resolveProfilingPrefix(config.profilingFilePrefix);
  options.profilingFilePrefix = resolved.path;
  options.profilingPathUnavailable = resolved.unavailable;
  return options;
}

// An artifact that keeps its weights in external files cannot be resolved from a
// byte buffer, and the runtime says so in a way that sounds like a broken path.
// The caller cannot fix a path here - it has to re-export - so it gets told that.
std::string explainLoadFailure(const std::string& runtimeMessage) {
  if (!mentionsExternalData(runtimeMessage)) {
    return runtimeMessage;
  }
  return "this loader builds the session from bytes, so the model must be a single "
         "file: the artifact keeps initializers in external data (" +
         runtimeMessage + ")";
}

// Resolution failures are load failures here: the caller handed over a model and
// what came back is "not there", which is what readModelBytes reports too. The
// base mismatch above stays CONFIG_INVALID because that one is a configuration
// mistake, not missing bytes.
std::string resolveShippedPath(const std::string& path) {
  const platform::PathResult result = platform::resolveAppResourcePath(path);
  if (!result.ok) {
    throw TextException(TextErrorCode::ModelLoadFailed, result.error);
  }
  return result.path;
}

}  // namespace

LoadedModelSession loadTextModelSessionFromFile(
    const ::margelo::nitro::onnx::text::ModelPath& path, const ModelConfig& config) {
  std::string resolved;
  switch (path.base) {
    case platform::ModelPathBase::RESOURCE:
    case platform::ModelPathBase::BUNDLE:
      resolved = resolveShippedPath(path.path);
      break;
    case platform::ModelPathBase::ASSET:
#if defined(__ANDROID__)
      resolved = resolveShippedPath(path.path);
#else
      throw TextException(TextErrorCode::ConfigInvalid, "base 'asset' is Android-only");
#endif
      break;
    case platform::ModelPathBase::ABSOLUTE:
      resolved = path.path;
      break;
  }

  const core::SessionOptions options = sessionOptionsFromConfig(config);
  LoadedModelSession loaded;
  try {
    auto session = std::make_shared<core::Session>(resolved, options);
    loaded.metadata = session->metadata();
    loaded.session = ns::serializedSession(ns::coreBackedSession(std::move(session)));
  } catch (const core::Error& error) {
    throw TextException(textCodeForCoreError(error.code(), ErrorStage::Load),
                        explainLoadFailure(error.what()));
  } catch (const std::exception& error) {
    throw TextException(TextErrorCode::ModelLoadFailed, explainLoadFailure(error.what()));
  }
  return loaded;
}

LoadedModelSession loadTextModelSession(const std::string& bytes, const ModelConfig& config) {
  const core::SessionOptions options = sessionOptionsFromConfig(config);

  LoadedModelSession loaded;
  try {
    auto session = std::make_shared<core::Session>(bytes.data(), bytes.size(), options);
    loaded.metadata = session->metadata();
    loaded.session = ns::serializedSession(ns::coreBackedSession(std::move(session)));
  } catch (const core::Error& error) {
    throw TextException(textCodeForCoreError(error.code(), ErrorStage::Load),
                        explainLoadFailure(error.what()));
  } catch (const std::exception& error) {
    throw TextException(TextErrorCode::ModelLoadFailed, explainLoadFailure(error.what()));
  }
  return loaded;
}

}  // namespace nitro::onnx::text
