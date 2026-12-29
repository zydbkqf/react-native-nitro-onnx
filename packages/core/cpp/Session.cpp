#include "nitro_onnx/core/session.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <functional>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>

#include "internal/api.hpp"
#include "internal/env_internal.hpp"
#include "internal/ep_registry.hpp"
#include "internal/fallback.hpp"
#include "internal/metadata_internal.hpp"
#include "internal/session_impl.hpp"
#include "internal/tensor_impl.hpp"

namespace nitro_onnx::core {
namespace {

detail::SessionOptionsPtr buildOptions(const SessionOptions& options,
                                       const std::vector<std::string>& skipped) {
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

  if (options.profilingFilePrefix.has_value() && !options.profilingFilePrefix->empty()) {
    detail::throwStatus(detail::api().EnableProfiling(raw, options.profilingFilePrefix->c_str()),
                        Error::Code::SessionCreationFailed, "enable profiling");
  }

  detail::appendExecutionProviders(options, raw, skipped);
  return result;
}

using CreateSessionCall = std::function<OrtStatus*(OrtSessionOptions*, OrtSession**)>;

struct SessionAttempt {
  OrtSession* session = nullptr;
  std::string error;
};

SessionAttempt attemptSession(const SessionOptions& options, const CreateSessionCall& create,
                              const std::vector<std::string>& skipped) {
  SessionAttempt attempt;
  detail::SessionOptionsPtr ortOptions = buildOptions(options, skipped);
  OrtStatus* status = create(ortOptions.get(), &attempt.session);
  if (status != nullptr) {
    // Ownership first: copying the message can throw, and the status must not
    // survive that.
    const detail::StatusOwner owner(status);
    attempt.error = detail::api().GetErrorMessage(status);
    attempt.session = nullptr;
  }
  return attempt;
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

OrtSession* createWithFallback(const SessionOptions& options, const CreateSessionCall& create,
                               const std::string& target) {
  OrtSession* created = nullptr;
  const detail::FallbackOutcome outcome = detail::runFallbackLoop(
      options, [&](const std::vector<std::string>& skipped) {
        SessionAttempt attempt = attemptSession(options, create, skipped);
        created = attempt.session;
        detail::FallbackAttemptResult result;
        result.succeeded = attempt.session != nullptr;
        result.error = std::move(attempt.error);
        return result;
      });

  // The fallback loop hands the session over inside the outcome: until the
  // caller owns it, a throwing log line or message build must not leak it.
  struct SessionRelease {
    OrtSession* session;
    bool armed;
    ~SessionRelease() {
      if (armed && session != nullptr) {
        detail::api().ReleaseSession(session);
      }
    }
  } release{created, true};

  if (outcome.succeeded) {
    if (!outcome.skipped.empty()) {
      std::fprintf(stderr, "[nitro-onnx] session created after dropping optional providers\n");
    }
    release.armed = false;
    return created;
  }

  std::string message = target + ": " + outcome.finalError;
  if (outcome.attempts > 1) {
    message += " (retried after dropping optional execution providers)";
  }
  throw Error(Error::Code::ModelLoadFailed, message);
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

// Canonical non-CPU EP names requested by the caller, kept to classify the
// read-back node partition. CPU is the implicit fallback and is not a target.
std::vector<std::string> requestedEpCanonicalNames(const SessionOptions& options) {
  std::vector<std::string> names;
  for (const auto& preference : options.executionProviders) {
    const std::string canonical = detail::canonicalProviderName(preference.name);
    if (canonical != "CPUExecutionProvider") {
      names.push_back(canonical);
    }
  }
  return names;
}

// Ends profiling, reads the trace file back and stores the node partition.
// Profiling is diagnostic only: every ORT/IO/parse failure is recorded in
// `profilingError` rather than thrown, so a bad trace cannot break session
// teardown. The partition stays absent when the trace could not be read back.
// Idempotent: after the first run the trace is not read a second time.
constexpr std::size_t kMaxProfilingTraceBytes = 16 * 1024 * 1024;

void finishSessionProfiling(detail::SessionImpl& impl) noexcept {
  const bool profilingEnabled =
      impl.profilingPrefix.has_value() && !impl.profilingPrefix->empty();
  if (!profilingEnabled || impl.session == nullptr) {
    return;
  }
  if (impl.profilingFinished) {
    return;
  }
  impl.profilingFinished = true;
  try {
    OrtAllocator* allocator = nullptr;
    if (detail::api().GetAllocatorWithDefaultOptions(&allocator) != nullptr ||
        allocator == nullptr) {
      impl.profilingError = "could not obtain the default ORT allocator";
      return;
    }
    char* fileName = nullptr;
    OrtStatus* endStatus =
        detail::api().SessionEndProfiling(impl.session.get(), allocator, &fileName);
    if (endStatus != nullptr) {
      detail::api().ReleaseStatus(endStatus);
      impl.profilingError = "SessionEndProfiling returned an error";
      return;
    }
    std::string tracePath;
    if (fileName != nullptr) {
      tracePath = std::string(fileName);
      allocator->Free(allocator, fileName);
    }
    if (tracePath.empty()) {
      impl.profilingError = "profiling returned no trace file path";
      return;
    }
    std::ifstream in(tracePath, std::ios::binary);
    if (!in) {
      impl.profilingError = "could not open profiling trace: " + tracePath;
      return;
    }
    in.seekg(0, std::ios::end);
    const std::streamoff fileSize = in.tellg();
    in.seekg(0, std::ios::beg);
    if (fileSize == std::streamoff(-1) ||
        static_cast<std::size_t>(fileSize) > kMaxProfilingTraceBytes) {
      impl.profilingError = "profiling trace exceeds the size limit";
      return;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string trace = ss.str();
    if (trace.empty()) {
      impl.profilingError = "profiling trace is empty";
      return;
    }
    impl.profilingPartition = detail::parseNodePartition(trace);
    for (const auto& target : impl.requestedEps) {
      impl.executionByNodes.emplace(target,
          detail::classifyExecutionByNodes(*impl.profilingPartition, target));
    }
  } catch (const std::exception& error) {
    impl.profilingError = std::string("profiling readback failed: ") + error.what();
  } catch (...) {
    impl.profilingError = "profiling readback failed with an unknown error";
  }
}

}  // namespace

namespace detail {

FallbackPlan planFallback(const std::string& error, const SessionOptions& options,
                          const std::vector<std::string>& alreadySkipped) {
  FallbackPlan plan;
  plan.skip = alreadySkipped;

  // Strict mode forbids CPU takeover and forbids silently dropping a failing
  // provider to retry in a relaxed configuration: a failed session stays failed
  // instead of being retried as normal mode.
  if (cpuFallbackDisabled(options)) {
    return plan;
  }

  struct Optional {
    std::string canonical;
    std::vector<std::string> tokens;
  };
  std::vector<Optional> optional;
  for (const auto& preference : options.executionProviders) {
    if (preference.required) {
      continue;
    }
    const std::string canonical = canonicalProviderName(preference.name);
    if (canonical == "CPUExecutionProvider") {
      continue;
    }
    if (std::find(alreadySkipped.begin(), alreadySkipped.end(), canonical) !=
        alreadySkipped.end()) {
      continue;
    }
    optional.push_back({canonical, providerNameTokens(preference.name, canonical)});
  }
  if (optional.empty()) {
    return plan;
  }

  const std::string lower = toLowerCopy(error);
  for (const auto& candidate : optional) {
    for (const auto& token : candidate.tokens) {
      if (!token.empty() && lower.find(token) != std::string::npos) {
        plan.retry = true;
        plan.skip.push_back(candidate.canonical);
        return plan;
      }
    }
  }

  if (lower.find("provider") != std::string::npos) {
    plan.retry = true;
    for (const auto& candidate : optional) {
      plan.skip.push_back(candidate.canonical);
    }
  }
  return plan;
}

FallbackOutcome runFallbackLoop(const SessionOptions& options, const FallbackAttempt& attempt) {
  FallbackOutcome outcome;
  std::vector<std::string> skipped;
  FallbackAttemptResult result;

  for (;;) {
    result = attempt(skipped);
    ++outcome.attempts;
    if (result.succeeded) {
      outcome.succeeded = true;
      outcome.skipped = skipped;
      return outcome;
    }

    const FallbackPlan plan = planFallback(result.error, options, skipped);
    if (!plan.retry || plan.skip == skipped) {
      break;
    }

    std::string names;
    for (const auto& name : plan.skip) {
      names += (names.empty() ? "" : ", ") + name;
    }
    std::fprintf(stderr,
                 "[nitro-onnx] retrying without optional execution providers: %s (after: %s)\n",
                 names.c_str(), result.error.c_str());
    skipped = plan.skip;
  }

  outcome.skipped = skipped;
  outcome.finalError = result.error;
  return outcome;
}

}  // namespace detail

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

  impl_->profilingPrefix = options.profilingFilePrefix;
  impl_->profilingPathUnavailable = options.profilingPathUnavailable;
  impl_->requestedEps = requestedEpCanonicalNames(options);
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

  impl_->profilingPrefix = options.profilingFilePrefix;
  impl_->profilingPathUnavailable = options.profilingPathUnavailable;
  impl_->requestedEps = requestedEpCanonicalNames(options);
  initialize();
}

Session::Session(Session&& other) noexcept = default;

Session& Session::operator=(Session&& other) noexcept {
  if (this != &other) {
    // A moved-over session still owns a live impl; finish its profiling before
    // the old impl is replaced, otherwise the previous trace is never ended or
    // read back. The default move assignment would drop the old impl silently.
    if (impl_) {
      finishSessionProfiling(*impl_);
    }
    impl_ = std::move(other.impl_);
  }
  return *this;
}

Session::~Session() {
  if (impl_) {
    finishSessionProfiling(*impl_);
  }
}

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

void Session::finishProfiling() {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "session was moved from");
  }
  std::lock_guard<std::mutex> guard(impl_->mutex_);
  finishSessionProfiling(*impl_);
}

std::vector<ExecutionEvidence> Session::executionEvidence() const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "session was moved from");
  }
  std::lock_guard<std::mutex> guard(impl_->mutex_);
  std::vector<ExecutionEvidence> out;
  out.reserve(impl_->requestedEps.size());

  const bool profilingEnabled =
      impl_->profilingPrefix.has_value() && !impl_->profilingPrefix->empty();
  if (!profilingEnabled) {
    const char* reason = impl_->profilingPathUnavailable
        ? detail::kReasonProfilingPathUnavailable
        : "profiling is disabled";
    for (const auto& target : impl_->requestedEps) {
      ExecutionEvidence evidence;
      evidence.provider = target;
      evidence.state = EpExecutionState::NotCollected;
      evidence.reason = reason;
      out.push_back(std::move(evidence));
    }
    return out;
  }

  if (!impl_->profilingFinished) {
    for (const auto& target : impl_->requestedEps) {
      ExecutionEvidence evidence;
      evidence.provider = target;
      evidence.state = EpExecutionState::NotCollected;
      evidence.reason = "profiling has not been finished";
      out.push_back(std::move(evidence));
    }
    return out;
  }

  if (!impl_->profilingPartition.has_value()) {
    const std::string reason = impl_->profilingError.empty()
        ? "profiling trace was not collected" : impl_->profilingError;
    for (const auto& target : impl_->requestedEps) {
      ExecutionEvidence evidence;
      evidence.provider = target;
      evidence.state = EpExecutionState::AssignmentNotVerified;
      evidence.reason = reason;
      out.push_back(std::move(evidence));
    }
    return out;
  }

  const detail::NodePartition& partition = *impl_->profilingPartition;
  for (const auto& target : impl_->requestedEps) {
    ExecutionEvidence evidence;
    evidence.provider = target;
    evidence.totalNodes = partition.totalNodes();
    evidence.attributedNodes = partition.totalNodes() - partition.unattributedNodes;
    const auto classified = impl_->executionByNodes.find(target);
    if (classified != impl_->executionByNodes.end()) {
      evidence.state = classified->second.state;
      evidence.reason = classified->second.reason;
    } else {
      evidence.state = EpExecutionState::AssignmentNotVerified;
      evidence.reason = detail::kReasonUnverifiable;
    }
    out.push_back(std::move(evidence));
  }
  return out;
}

std::vector<Tensor> Session::run(const std::vector<std::string>& inputNames,
                                 const std::vector<Tensor>& inputs,
                                 const std::vector<std::string>& outputNames) const {
  if (impl_ == nullptr) {
    throw Error(Error::Code::InvalidArgument, "session was moved from");
  }
  std::lock_guard<std::mutex> guard(impl_->mutex_);
  const ModelMetadata& metadata = impl_->metadata;

  if (inputNames.size() != inputs.size()) {
    throw Error(Error::Code::InvalidArgument,
                "inputNames and inputs must have the same length");
  }
  if (inputs.size() > metadata.inputs.size()) {
    throw Error(Error::Code::InvalidArgument,
                "model expects at most " + std::to_string(metadata.inputs.size()) +
                    " inputs but " + std::to_string(inputs.size()) + " were provided");
  }
  // A short input list is forwarded on purpose: models may declare optional
  // inputs, and ONNX Runtime names the missing required one in its own error.
  // Rejecting every short list here made optional-input models unrunnable.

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
