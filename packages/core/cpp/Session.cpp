#include "nitro_onnx/core/session.hpp"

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

detail::SessionOptionsPtr buildOptions(const SessionOptions& options) {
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
  }
  detail::throwStatus(detail::api().SetSessionGraphOptimizationLevel(raw, level),
                      Error::Code::SessionCreationFailed, "set graph optimization level");

  if (options.logSeverity.has_value()) {
    detail::throwStatus(
        detail::api().SetSessionLogSeverityLevel(raw, static_cast<int>(*options.logSeverity)),
        Error::Code::SessionCreationFailed, "set session log severity");
  }

  for (const auto& entry : options.sessionConfigEntries) {
    detail::throwStatus(detail::api().AddSessionConfigEntry(raw, entry.key.c_str(),
                                                           entry.value.c_str()),
                        Error::Code::SessionCreationFailed,
                        "set session config entry \"" + entry.key + "\"");
  }

  detail::appendExecutionProviders(options, raw);
  return result;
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
  if (tensor.shape().size() != info.shape.size()) {
    throw Error(Error::Code::InvalidArgument,
                "input \"" + name + "\" rank is " + std::to_string(tensor.shape().size()) +
                    " but the model expects " + std::to_string(info.shape.size()));
  }
  for (size_t i = 0; i < info.shape.size(); ++i) {
    if (info.shape[i] >= 0 && tensor.shape()[i] != info.shape[i]) {
      throw Error(Error::Code::InvalidArgument,
                  "input \"" + name + "\" dimension " + std::to_string(i) + " is " +
                      std::to_string(tensor.shape()[i]) + " but the model expects " +
                      std::to_string(info.shape[i]));
    }
  }
}

}  // namespace

Session::Session(const std::string& modelPath, const SessionOptions& options)
    : impl_(std::make_unique<detail::SessionImpl>()) {
  static_assert(sizeof(ORTCHAR_T) == sizeof(char), "core passes model paths as UTF-8");

  detail::SessionOptionsPtr ortOptions = buildOptions(options);
  OrtSession* raw = nullptr;
  detail::throwStatus(detail::api().CreateSession(
                          detail::envHandle(),
                          reinterpret_cast<const ORTCHAR_T*>(modelPath.c_str()), ortOptions.get(),
                          &raw),
                      Error::Code::ModelLoadFailed, "load model \"" + modelPath + "\"");
  impl_->session.reset(raw);
  initialize();
}

Session::Session(const void* modelBytes, size_t modelSize, const SessionOptions& options)
    : impl_(std::make_unique<detail::SessionImpl>()) {
  if (modelBytes == nullptr || modelSize == 0) {
    throw Error(Error::Code::InvalidArgument, "model buffer is empty");
  }

  detail::SessionOptionsPtr ortOptions = buildOptions(options);
  OrtSession* raw = nullptr;
  detail::throwStatus(detail::api().CreateSessionFromArray(
                          detail::envHandle(), modelBytes, modelSize, ortOptions.get(), &raw),
                      Error::Code::ModelLoadFailed, "load model from memory");
  impl_->session.reset(raw);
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

const ModelMetadata& Session::metadata() const noexcept { return impl_->metadata; }

const std::vector<std::string>& Session::activeProviders() const noexcept {
  return impl_->activeProviders;
}

std::vector<Tensor> Session::run(const std::vector<std::string>& inputNames,
                                 const std::vector<Tensor>& inputs,
                                 const std::vector<std::string>& outputNames) const {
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
