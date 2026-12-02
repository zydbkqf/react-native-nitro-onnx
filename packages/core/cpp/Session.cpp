#include "nitro_onnx/core/session.hpp"

#include <cctype>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_set>
#include <utility>

#include "internal/api.hpp"
#include "internal/env_internal.hpp"
#include "internal/ep_registry.hpp"
#include "internal/metadata_internal.hpp"
#include "internal/session_impl.hpp"
#include "internal/tensor_impl.hpp"

namespace nitro_onnx::core {
namespace {

detail::SessionOptionsPtr buildOptions(const SessionOptions& options, bool includeOptional) {
  OrtSessionOptions* raw = nullptr;
  detail::throwStatus(detail::api().CreateSessionOptions(&raw), Error::Code::SessionCreationFailed,
                      "create session options");
  detail::SessionOptionsPtr result(raw);

  if (options.intraOpThreads < 0 || options.interOpThreads < 0) {
    throw Error(Error::Code::InvalidArgument, "thread counts must not be negative");
  }
  if (options.intraOpThreads > 0) {
    detail::throwStatus(detail::api().SetIntraOpNumThreads(raw, options.intraOpThreads),
                        Error::Code::SessionCreationFailed, "set intra-op thread count");
  }
  if (options.interOpThreads > 0) {
    detail::throwStatus(detail::api().SetInterOpNumThreads(raw, options.interOpThreads),
                        Error::Code::SessionCreationFailed, "set inter-op thread count");
  }

  GraphOptimizationLevel level = ORT_ENABLE_ALL;
  switch (options.optimization) {
    case Optimization::Disabled:
      level = ORT_DISABLE_ALL;
      break;
    case Optimization::Basic:
      level = ORT_ENABLE_BASIC;
      break;
    case Optimization::Extended:
      level = ORT_ENABLE_EXTENDED;
      break;
    case Optimization::All:
      level = ORT_ENABLE_ALL;
      break;
    default:
      throw Error(Error::Code::InvalidArgument, "invalid graph optimization level");
  }
  detail::throwStatus(detail::api().SetSessionGraphOptimizationLevel(raw, level),
                      Error::Code::SessionCreationFailed, "set graph optimization level");

  if (options.logSeverity.has_value()) {
    const int severity = static_cast<int>(*options.logSeverity);
    if (severity < 0 || severity > 4) {
      throw Error(Error::Code::InvalidArgument, "invalid session log severity");
    }
    detail::throwStatus(detail::api().SetSessionLogSeverityLevel(raw, severity),
                        Error::Code::SessionCreationFailed, "set session log severity");
  }

  for (const auto& entry : options.sessionConfigEntries) {
    detail::throwStatus(detail::api().AddSessionConfigEntry(raw, entry.key.c_str(),
                                                           entry.value.c_str()),
                        Error::Code::SessionCreationFailed,
                        "set session config entry \"" + entry.key + "\"");
  }

  detail::appendExecutionProviders(options, raw, includeOptional);
  return result;
}

using CreateSessionCall = std::function<OrtStatus*(OrtSessionOptions*, OrtSession**)>;

struct SessionAttempt {
  OrtSession* session = nullptr;
  std::string error;
};

SessionAttempt attemptSession(const SessionOptions& options, const CreateSessionCall& create,
                              bool includeOptional) {
  SessionAttempt attempt;
  detail::SessionOptionsPtr ortOptions = buildOptions(options, includeOptional);
  OrtStatus* status = create(ortOptions.get(), &attempt.session);
  if (status != nullptr) {
    attempt.error = detail::api().GetErrorMessage(status);
    detail::api().ReleaseStatus(status);
    attempt.session = nullptr;
  }
  return attempt;
}

bool hasOptionalProvider(const SessionOptions& options) {
  for (const auto& preference : options.executionProviders) {
    if (preference.required) {
      continue;
    }
    if (detail::canonicalProviderName(preference.name) != "CPUExecutionProvider") {
      return true;
    }
  }
  return false;
}

std::string toLowerCopy(std::string text) {
  for (char& character : text) {
    character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
  }
  return text;
}

// ORT reports provider failures in free-form text such as
// "Failed to initialize QNN backend", so match the name the caller wrote, the
// canonical name and the short alias ("qnn", "coreml", ...). This stays
// best-effort: ONNX Runtime offers no structured error classification.
std::vector<std::string> providerNameTokens(const std::string& rawName,
                                            const std::string& canonical) {
  std::vector<std::string> tokens = {toLowerCopy(rawName), toLowerCopy(canonical)};

  constexpr const char* kSuffix = "executionprovider";
  const std::string lowerCanonical = toLowerCopy(canonical);
  if (lowerCanonical.size() > std::strlen(kSuffix) &&
      lowerCanonical.compare(lowerCanonical.size() - std::strlen(kSuffix), std::strlen(kSuffix),
                             kSuffix) == 0) {
    tokens.push_back(lowerCanonical.substr(0, lowerCanonical.size() - std::strlen(kSuffix)));
  }
  return tokens;
}

bool failureMentionsProvider(const std::string& message, const SessionOptions& options) {
  const std::string lower = toLowerCopy(message);
  if (lower.find("provider") != std::string::npos) {
    return true;
  }
  for (const auto& preference : options.executionProviders) {
    if (preference.required) {
      continue;
    }
    for (const auto& token : providerNameTokens(preference.name,
                                               detail::canonicalProviderName(preference.name))) {
      if (!token.empty() && lower.find(token) != std::string::npos) {
        return true;
      }
    }
  }
  return false;
}

OrtSession* createWithFallback(const SessionOptions& options, const CreateSessionCall& create,
                               const std::string& target) {
  SessionAttempt first = attemptSession(options, create, true);
  if (first.session != nullptr) {
    return first.session;
  }

  if (!hasOptionalProvider(options) || !failureMentionsProvider(first.error, options)) {
    throw Error(Error::Code::ModelLoadFailed, target + ": " + first.error);
  }

  std::fprintf(stderr,
               "[nitro-onnx] %s failed, retrying without optional execution providers: %s\n",
               target.c_str(), first.error.c_str());
  SessionAttempt retry = attemptSession(options, create, false);
  if (retry.session != nullptr) {
    std::fprintf(stderr, "[nitro-onnx] session created without optional execution providers\n");
    return retry.session;
  }
  throw Error(Error::Code::ModelLoadFailed,
              target + ": " + first.error +
                  " (retry without optional execution providers also failed: " + retry.error +
                  ")");
}

void validateTensor(const Tensor& tensor, const TensorInfo& info, const std::string& name) {
  if (!info.isTensor) {
    throw Error(Error::Code::UnsupportedType,
                "input \"" + name + "\" is a " + info.typeName + "; only tensors are supported");
  }
  if (tensor.dtype() != info.dtype) {
    throw Error(Error::Code::InvalidArgument,
                "input \"" + name + "\" dtype is " + toString(tensor.dtype()) + " but the model "
                    "expects " + toString(info.dtype));
  }
  const std::vector<int64_t>& shape = tensor.shape();
  if (shape.size() != info.shape.size()) {
    throw Error(Error::Code::InvalidArgument,
                "input \"" + name + "\" rank is " + std::to_string(shape.size()) +
                    " but the model expects " + std::to_string(info.shape.size()));
  }
  for (size_t i = 0; i < info.shape.size(); ++i) {
    if (info.shape[i] >= 0 && shape[i] != info.shape[i]) {
      throw Error(Error::Code::InvalidArgument,
                  "input \"" + name + "\" dimension " + std::to_string(i) + " is " +
                      std::to_string(shape[i]) + " but the model expects " +
                      std::to_string(info.shape[i]));
    }
  }
}

}  // namespace

Session::Session(const std::string& modelPath, const SessionOptions& options)
    : impl_(std::make_unique<detail::SessionImpl>()) {
  static_assert(sizeof(ORTCHAR_T) == sizeof(char), "core passes model paths as UTF-8");

  impl_->session.reset(createWithFallback(
      options,
      [&modelPath](OrtSessionOptions* ortOptions, OrtSession** out) {
        return detail::api().CreateSession(
            detail::envHandle(), reinterpret_cast<const ORTCHAR_T*>(modelPath.c_str()), ortOptions,
            out);
      },
      "load model \"" + modelPath + "\""));

  initialize();
}

Session::Session(const void* modelBytes, size_t modelSize, const SessionOptions& options)
    : impl_(std::make_unique<detail::SessionImpl>()) {
  if (modelBytes == nullptr || modelSize == 0) {
    throw Error(Error::Code::InvalidArgument, "model buffer is empty");
  }

  impl_->session.reset(createWithFallback(
      options,
      [modelBytes, modelSize](OrtSessionOptions* ortOptions, OrtSession** out) {
        return detail::api().CreateSessionFromArray(detail::envHandle(), modelBytes, modelSize,
                                                     ortOptions, out);
      },
      "load model from memory"));

  initialize();
}

Session::Session(Session&& other) noexcept = default;

Session& Session::operator=(Session&& other) noexcept = default;

Session::~Session() = default;

void Session::initialize() {
  impl_->metadata = detail::readMetadata(impl_->session.get());

  for (size_t i = 0; i < impl_->metadata.inputs.size(); ++i) {
    if (!impl_->inputIndex.emplace(impl_->metadata.inputs[i].name, i).second) {
      throw Error(Error::Code::SessionCreationFailed,
                  "model declares the input \"" + impl_->metadata.inputs[i].name + "\" twice");
    }
  }
  for (size_t i = 0; i < impl_->metadata.outputs.size(); ++i) {
    if (!impl_->outputIndex.emplace(impl_->metadata.outputs[i].name, i).second) {
      throw Error(Error::Code::SessionCreationFailed,
                  "model declares the output \"" + impl_->metadata.outputs[i].name + "\" twice");
    }
  }

  impl_->activeProviders = detail::queryActiveProviders(impl_->session.get(),
                                                        impl_->metadata.inputs.size(),
                                                        impl_->metadata.outputs.size());
}

const ModelMetadata& Session::metadata() const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "session was moved from");
  }
  return impl_->metadata;
}

const std::vector<std::string>& Session::activeProviders() const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "session was moved from");
  }
  return impl_->activeProviders;
}

std::vector<Tensor> Session::run(const std::vector<std::string>& inputNames,
                                 const std::vector<Tensor>& inputs,
                                 const std::vector<std::string>& outputNames) const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "session was moved from");
  }
  const ModelMetadata& metadata = impl_->metadata;

  if (inputNames.size() != inputs.size()) {
    throw Error(Error::Code::InvalidArgument,
                "inputNames and inputs must have the same length");
  }
  if (inputs.size() != metadata.inputs.size()) {
    throw Error(Error::Code::InvalidArgument,
                "model expects " + std::to_string(metadata.inputs.size()) + " inputs but " +
                    std::to_string(inputs.size()) + " were provided");
  }

  std::unordered_set<std::string> seenInputs;
  std::vector<const char*> ortInputNames;
  std::vector<const OrtValue*> ortInputValues;
  ortInputNames.reserve(inputs.size());
  ortInputValues.reserve(inputs.size());

  for (size_t i = 0; i < inputs.size(); ++i) {
    const std::string& name = inputNames[i];
    const auto found = impl_->inputIndex.find(name);
    if (found == impl_->inputIndex.end()) {
      throw Error(Error::Code::InvalidArgument,
                  "model has no input named \"" + name + "\"");
    }
    if (!seenInputs.insert(name).second) {
      throw Error(Error::Code::InvalidArgument, "input \"" + name + "\" was provided twice");
    }
    validateTensor(inputs[i], metadata.inputs[found->second], name);
    ortInputNames.push_back(name.c_str());
    ortInputValues.push_back(detail::TensorAccess::value(inputs[i]));
  }

  std::vector<std::string> resolvedOutputs;
  if (outputNames.empty()) {
    resolvedOutputs.reserve(metadata.outputs.size());
    for (const auto& output : metadata.outputs) {
      resolvedOutputs.push_back(output.name);
    }
  } else {
    resolvedOutputs = outputNames;
  }

  std::unordered_set<std::string> seenOutputs;
  std::vector<const char*> ortOutputNames;
  ortOutputNames.reserve(resolvedOutputs.size());
  for (const auto& name : resolvedOutputs) {
    const auto found = impl_->outputIndex.find(name);
    if (found == impl_->outputIndex.end()) {
      throw Error(Error::Code::InvalidArgument,
                  "model has no output named \"" + name + "\"");
    }
    if (!seenOutputs.insert(name).second) {
      throw Error(Error::Code::InvalidArgument, "output \"" + name + "\" was requested twice");
    }
    if (!metadata.outputs[found->second].isTensor) {
      throw Error(Error::Code::UnsupportedType,
                  "output \"" + name + "\" is a " + metadata.outputs[found->second].typeName +
                      "; only tensors are supported");
    }
    ortOutputNames.push_back(name.c_str());
  }

  std::vector<OrtValue*> ortOutputs(resolvedOutputs.size(), nullptr);
  auto releaseOutputs = [&ortOutputs]() {
    for (OrtValue*& value : ortOutputs) {
      if (value != nullptr) {
        detail::api().ReleaseValue(value);
        value = nullptr;
      }
    }
  };

  OrtStatus* status = detail::api().Run(
      impl_->session.get(), nullptr, ortInputNames.data(), ortInputValues.data(),
      ortInputValues.size(), ortOutputNames.data(), ortOutputNames.size(), ortOutputs.data());
  if (status != nullptr) {
    releaseOutputs();
    detail::throwStatus(status, Error::Code::InferenceFailed, "run model");
  }

  std::vector<Tensor> results;
  results.reserve(ortOutputs.size());
  try {
    for (OrtValue*& output : ortOutputs) {
      OrtValue* raw = output;
      output = nullptr;
      results.push_back(Tensor::adopt(raw));
    }
  } catch (...) {
    releaseOutputs();
    throw;
  }
  return results;
}

}  // namespace nitro_onnx::core
