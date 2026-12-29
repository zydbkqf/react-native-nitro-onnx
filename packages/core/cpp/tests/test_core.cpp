#include "nitro_onnx/core/core.hpp"

#include "internal/ep_registry.hpp"
#include "internal/coreml_options.hpp"
#include "internal/evidence.hpp"
#include "internal/fallback.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

using namespace nitro_onnx::core;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

template <typename Fn>
bool throwsWithCode(Fn&& fn, Error::Code code) {
  try {
    fn();
  } catch (const Error& error) {
    return error.code() == code;
  } catch (...) {
    return false;
  }
  return false;
}

// Like throwsWithCode, but also requires the ORT error message to contain
// every lowercased snippet. Used to tell a strict-mode CPU-fallback rejection
// apart from an unrelated model load failure; the snippets are matched on the
// returned Error message, not on io EP attribution.
template <typename Fn>
bool throwsWithCodeAndMessage(Fn&& fn, Error::Code code,
                              std::initializer_list<const char*> snippets) {
  try {
    fn();
  } catch (const Error& error) {
    if (error.code() != code) {
      return false;
    }
    std::string message = error.what();
    std::transform(message.begin(), message.end(), message.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    for (const char* snippet : snippets) {
      if (message.find(snippet) == std::string::npos) {
        return false;
      }
    }
    return true;
  } catch (...) {
    return false;
  }
  return false;
}

void testDtypes() {
  check(elementSize(DType::Float32) == 4, "float32 is 4 bytes");
  check(elementSize(DType::Float16) == 2, "float16 is 2 bytes");
  check(elementSize(DType::Int64) == 8, "int64 is 8 bytes");
  check(elementSize(DType::Bool) == 1, "bool is 1 byte");
  check(std::strcmp(toString(DType::UInt8), "uint8") == 0, "uint8 name");
}

void testTensorValidation() {
  float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};

  check(throwsWithCode(
            [&] { Tensor::fromData(nullptr, 4, {1}, DType::Float32); },
            Error::Code::InvalidArgument),
        "null data for a non-empty tensor is rejected");
  check(throwsWithCode(
            [&] { Tensor::fromData(data, 8, {1}, DType::Float32); },
            Error::Code::InvalidArgument),
        "byte size must match shape");
  check(throwsWithCode(
            [&] { Tensor::fromData(data, 4, {-1, 1}, DType::Float32); },
            Error::Code::InvalidArgument),
        "negative dimensions are rejected");
  check(throwsWithCode(
            [&] { Tensor::fromData(data, 8, {INT64_MAX, 2}, DType::Float32); },
            Error::Code::InvalidArgument),
        "element count overflow is rejected");

  auto scalar = Tensor::fromData(data, 4, {}, DType::Float32);
  check(scalar.shape().empty(), "scalar has rank 0");
  check(scalar.byteSize() == 4, "scalar has one element");

  auto empty = Tensor::fromData(nullptr, 0, {0, 3}, DType::Float32);
  check(empty.byteSize() == 0, "zero-dimension tensor has no bytes");

  auto matrix = Tensor::fromData(data, 16, {2, 2}, DType::Float32);
  check(matrix.byteSize() == 16, "2x2 float32 is 16 bytes");

  float copy[4] = {};
  matrix.copyTo(copy, sizeof(copy));
  check(std::memcmp(copy, data, sizeof(copy)) == 0, "copyTo copies the data");
  check(throwsWithCode([&] { matrix.copyTo(copy, 32); }, Error::Code::InvalidArgument),
        "copyTo rejects oversized copies");

  float partial = 0.0f;
  matrix.copyTo(&partial, sizeof(partial));
  check(partial == 1.0f, "copyTo supports partial copies");

  Tensor moved = std::move(matrix);
  check(moved.byteSize() == 16, "moved tensor keeps its data");
  check(throwsWithCode([&] { (void)matrix.byteSize(); }, Error::Code::InvalidArgument),
        "moved-from tensor rejects byteSize");
  check(throwsWithCode([&] { (void)matrix.data(); }, Error::Code::InvalidArgument),
        "moved-from tensor rejects data");

  check(throwsWithCode(
            [&] { Tensor::fromData(data, 16, {3}, DType::Float32); },
            Error::Code::InvalidArgument),
        "bytes vs shape mismatch with a different rank");
}

void testBuffersOnly() {
  // The buffer outlives nothing here, but metadata should stay consistent.
  std::vector<float> samples(512, 0.0f);
  auto tensor = Tensor::fromData(samples.data(), samples.size() * sizeof(float), {1, 512},
                                 DType::Float32);
  check(tensor.shape() == std::vector<int64_t>({1, 512}), "shape is preserved");
  check(tensor.data() == samples.data(), "input tensor borrows the buffer");
}

void testFallbackPolicy() {
  SessionOptions options;
  options.executionProviders = {{"qnn", false, {}}, {"xnnpack", false, {}}};

  const auto qnnPlan = detail::planFallback("Failed to initialize QNN backend", options, {});
  check(qnnPlan.retry, "a specific provider failure retries");
  check(qnnPlan.skip.size() == 1 && qnnPlan.skip[0] == "QNNExecutionProvider",
        "only the failing optional provider is skipped");

  const auto genericPlan =
      detail::planFallback("Failed to create session: execution provider error", options, {});
  check(genericPlan.retry, "a generic provider failure retries");
  check(genericPlan.skip.size() == 2, "a generic failure drops every optional provider");

  const auto modelPlan = detail::planFallback("Load model failed: file is corrupt", options, {});
  check(!modelPlan.retry, "a model error does not retry");

  SessionOptions requiredOnly;
  requiredOnly.executionProviders = {{"qnn", true, {}}};
  check(!detail::planFallback("QNN provider failed", requiredOnly, {}).retry,
        "a required provider is never retried away");

  SessionOptions mixed;
  mixed.executionProviders = {{"qnn", true, {}}, {"xnnpack", false, {}}};
  const auto mixedPlan = detail::planFallback("QNN provider failed", mixed, {});
  check(mixedPlan.retry && mixedPlan.skip.size() == 1 &&
            mixedPlan.skip[0] == "XNNPACKExecutionProvider",
        "only optional providers are skipped around a required one");

  // First attempt fails on QNN, the retry without it succeeds.
  const auto specific = detail::runFallbackLoop(options, [](const std::vector<std::string>& skipped) {
    detail::FallbackAttemptResult result;
    if (skipped.empty()) {
      result.succeeded = false;
      result.error = "Failed to initialize QNN backend";
    } else {
      result.succeeded = true;
    }
    return result;
  });
  check(specific.succeeded && specific.attempts == 2, "the second attempt can succeed");
  check(specific.skipped.size() == 1 && specific.skipped[0] == "QNNExecutionProvider",
        "the retry only drops the failing provider");

  const auto generic = detail::runFallbackLoop(options, [](const std::vector<std::string>& skipped) {
    detail::FallbackAttemptResult result;
    if (skipped.size() < 2) {
      result.succeeded = false;
      result.error = "execution provider initialization failed";
    } else {
      result.succeeded = true;
    }
    return result;
  });
  check(generic.succeeded && generic.attempts == 2, "generic failures converge on a retry");

  // Required providers stay in place, so a persistent failure is reported.
  const auto blocked = detail::runFallbackLoop(mixed, [](const std::vector<std::string>&) {
    detail::FallbackAttemptResult result;
    result.succeeded = false;
    result.error = "QNN provider failed";
    return result;
  });
  check(!blocked.succeeded && blocked.attempts == 2, "a required failure cannot be retried away");
  check(blocked.skipped.size() == 1 && blocked.skipped[0] == "XNNPACKExecutionProvider",
        "the required provider is not skipped");
}

void testProviderList() {
  auto providers = listProviders();
  check(providers.size() == 5, "listProviders reports the five supported providers");

  bool cpuAvailable = false;
  bool sawXnnpack = false;
  bool sawNames = true;
  for (const auto& provider : providers) {
    if (provider.name == "CPUExecutionProvider") {
      cpuAvailable = provider.available;
    }
    if (provider.name == "XNNPACKExecutionProvider") {
      sawXnnpack = true;
      check(provider.device == "CPU", "XNNPACK is reported as a CPU-side provider");
    }
    if (provider.name.empty()) {
      sawNames = false;
    }
    if (!provider.available && provider.reason.empty()) {
      ++failures;
      std::fprintf(stderr, "FAIL: unavailable provider %s has no reason\n", provider.name.c_str());
    }
  }
  check(cpuAvailable, "CPU is available");
  check(sawXnnpack, "XNNPACK is listed");
  check(sawNames, "every provider has a name");

  // The internal probe's runtime state must agree with its availability flag:
  // probe-passed resolves to Ready, any registration/device/init gap to
  // RegistrationFailed. Registered/InitializationFailed stay for the real
  // session-creation path and the standalone probe cannot produce them yet.
  const auto cpuProbe = detail::probeProvider("CPUExecutionProvider");
  check(cpuProbe.runtimeState == detail::EpRuntimeState::Ready,
        "CPU probe reports Ready");
  check(cpuProbe.available, "CPU probe reports available");
  // The QNN probe is environment-dependent: a QNN closure on a Qualcomm device
  // reports Ready, a host/CPU closure reports RegistrationFailed. Do not hardcode
  // "unavailable" — that would fail on a real QNN device. The staged gate / state
  // consistency for every provider is checked in the loop below.
  const auto qnnProbe = detail::probeProvider("QNNExecutionProvider");
  if (qnnProbe.available) {
    check(qnnProbe.runtimeState == detail::EpRuntimeState::Ready,
          "available QNN probe reports Ready");
  } else {
    check(qnnProbe.runtimeState == detail::EpRuntimeState::RegistrationFailed,
          "unavailable probe reports RegistrationFailed, not Ready");
  }

  // The staged gates must agree with the derived availability and runtime state.
  // `available` is the conjunction of factory registration, device presence and
  // append readiness; an enumerated vendor device must not rescue a provider whose
  // factory was not compiled in (the old !compiled && hasDevice = available
  // collapse). Each unavailable probe also carries a non-empty reason.
  const std::vector<std::string> stagedNames = {"CPUExecutionProvider", "XNNPACKExecutionProvider",
                                                "CoreMLExecutionProvider", "NnapiExecutionProvider",
                                                "QNNExecutionProvider"};
  for (const auto& name : stagedNames) {
    const auto probe = detail::probeProvider(name);
    const bool stagesReady = probe.factoryRegistered && probe.devicePresent && probe.appendReady;
    check(probe.available == stagesReady,
          "probe availability equals the staged gates for " + name);
    if (!probe.available) {
      check(!probe.reason.empty(), "unavailable probe " + name + " carries a reason");
      check(probe.runtimeState != detail::EpRuntimeState::Ready,
            "unavailable probe " + name + " is not Ready");
    } else {
      check(probe.runtimeState == detail::EpRuntimeState::Ready,
            "ready probe " + name + " reports Ready");
    }
  }
}

std::vector<uint8_t> makeBuffer(DType dtype, const std::vector<int64_t>& shape, float floatValue,
                                int64_t intValue) {
  size_t elements = 1;
  for (int64_t dimension : shape) {
    elements *= static_cast<size_t>(dimension);
  }
  const size_t bytes = elements * elementSize(dtype);
  std::vector<uint8_t> buffer(bytes, 0);
  if (dtype == DType::Int64) {
    std::vector<int64_t> values(elements, intValue);
    std::memcpy(buffer.data(), values.data(), bytes);
  } else if (dtype == DType::Float32) {
    std::vector<float> values(elements, floatValue);
    std::memcpy(buffer.data(), values.data(), bytes);
  }
  return buffer;
}

std::vector<uint8_t> readFile(const std::string& path) {
  FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return {};
  }
  std::fseek(file, 0, SEEK_END);
  const long size = std::ftell(file);
  std::fseek(file, 0, SEEK_SET);
  std::vector<uint8_t> bytes(static_cast<size_t>(size));
  const size_t read = std::fread(bytes.data(), 1, bytes.size(), file);
  std::fclose(file);
  bytes.resize(read);
  return bytes;
}

void buildInputs(const ModelMetadata& metadata, std::vector<std::vector<uint8_t>>& storage,
                 std::vector<std::string>& names, std::vector<Tensor>& tensors,
                 bool corruptFirstShape) {
  storage.reserve(metadata.inputs.size());
  names.reserve(metadata.inputs.size());
  tensors.reserve(metadata.inputs.size());

  for (size_t index = 0; index < metadata.inputs.size(); ++index) {
    const auto& info = metadata.inputs[index];
    std::vector<int64_t> shape = info.shape;
    for (auto& dimension : shape) {
      if (dimension < 0) {
        dimension = 1;
      }
    }
    if (info.name == "input" && shape.size() == 2) {
      shape[0] = 1;
      shape[1] = 512;
    }
    if (corruptFirstShape && index == 0 && shape.size() >= 2) {
      shape.back() += 1;
    }

    const bool isSampleRate = info.dtype == DType::Int64 && shape.empty();
    storage.push_back(makeBuffer(info.dtype, shape, 0.0f, isSampleRate ? 16000 : 0));
    names.push_back(info.name);
    tensors.push_back(
        Tensor::fromData(storage.back().data(), storage.back().size(), shape, info.dtype));
  }
}

void testModel(const std::string& modelPath) {
  SessionOptions options;
  options.intraOpThreads = 2;
  options.optimization = Optimization::Basic;

  Session session(modelPath, options);
  const auto& metadata = session.metadata();

  std::string active;
  for (const auto& provider : session.activeProviders()) {
    active += (active.empty() ? "" : ",") + provider;
  }
  std::printf("model: %zu inputs, %zu outputs, active providers: %s\n", metadata.inputs.size(),
              metadata.outputs.size(), active.empty() ? "(none)" : active.c_str());

  check(!metadata.inputs.empty(), "model has inputs");
  check(!metadata.outputs.empty(), "model has outputs");
  check(!session.activeProviders().empty(), "active providers are reported");
  check(std::find(session.activeProviders().begin(), session.activeProviders().end(),
                  std::string("CPUExecutionProvider")) != session.activeProviders().end(),
        "CPU is attributed to the model");

  for (const auto& info : metadata.inputs) {
    check(info.isTensor, "input " + info.name + " is a tensor");
    check(info.symbols.size() == info.shape.size(), "input symbols match rank");
  }

  // Build inputs from metadata only: silero-vad wants float samples, an int64
  // sample rate and two state tensors.
  std::vector<std::vector<uint8_t>> buffers;
  std::vector<std::string> inputNames;
  std::vector<Tensor> inputs;
  buildInputs(metadata, buffers, inputNames, inputs, false);

  std::vector<Tensor> outputs = session.run(inputNames, inputs, {});
  check(outputs.size() == metadata.outputs.size(), "all outputs are returned");

  for (size_t i = 0; i < outputs.size(); ++i) {
    check(outputs[i].dtype() == metadata.outputs[i].dtype, "output dtype matches metadata");
    check(outputs[i].byteSize() > 0, "output carries data");
  }

  for (size_t i = 0; i < metadata.outputs.size(); ++i) {
    if (metadata.outputs[i].name != "output" || outputs[i].dtype() != DType::Float32) {
      continue;
    }
    const auto* data = static_cast<const float*>(outputs[i].data());
    const size_t count = outputs[i].byteSize() / sizeof(float);
    for (size_t j = 0; j < count; ++j) {
      check(std::isfinite(data[j]), "output probability is finite");
      check(data[j] >= -0.01f && data[j] <= 1.01f, "output probability is in range");
    }
  }

  // Wrong shape must be caught before ONNX Runtime. The tensor itself has to be
  // internally consistent, so the model-level check is what rejects it.
  if (metadata.inputs.front().shape.size() >= 2) {
    std::vector<std::vector<uint8_t>> badStorage;
    std::vector<std::string> badNames;
    std::vector<Tensor> badInputs;
    buildInputs(metadata, badStorage, badNames, badInputs, true);
    check(throwsWithCode([&] { session.run(badNames, badInputs, {}); },
                         Error::Code::InvalidArgument),
          "shape mismatch is rejected before ONNX Runtime");
  }

  // Duplicate names and unknown names.
  check(throwsWithCode(
            [&] {
              std::vector<std::string> names = inputNames;
              names[0] = "missing-input";
              session.run(names, inputs, {});
            },
            Error::Code::InvalidArgument),
        "unknown input name is rejected");

  // The same model loaded from memory.
  {
    const auto bytes = readFile(modelPath);
    check(!bytes.empty(), "model file is readable");
    Session memorySession(bytes.data(), bytes.size(), options);
    check(memorySession.metadata().inputs.size() == metadata.inputs.size(),
          "memory session metadata matches the file session");
    check(!memorySession.activeProviders().empty(), "memory session reports providers");
  }

  // An unavailable, non-required provider degrades instead of failing.
  bool qnnAvailable = false;
  for (const auto& provider : listProviders()) {
    if (provider.name == "QNNExecutionProvider") {
      qnnAvailable = provider.available;
    }
  }
  if (!qnnAvailable) {
    SessionOptions fallbackOptions;
    fallbackOptions.executionProviders = {{"qnn", false, {}}};
    Session fallbackSession(modelPath, fallbackOptions);
    const auto& providers = fallbackSession.activeProviders();
    check(std::find(providers.begin(), providers.end(), std::string("CPUExecutionProvider")) !=
              providers.end(),
          "non-required QNN falls back to CPU");
  }
}

// Profiling evidence lifecycle and move-assignment profiling teardown. Requires
// a real model; skipped otherwise.
void testSessionProfilingAndMove(const std::string& modelPath) {
  SessionOptions profOptions;
  profOptions.profilingFilePrefix = "/tmp/nitro_onnx_prof_test";
  // Request XNNPACK as an optional EP so the requested-EP list is non-empty;
  // the session still falls back to CPU when XNNPACK cannot take the nodes.
  profOptions.executionProviders = {{"xnnpack", false, {}}};

  Session first(modelPath, profOptions);

  // Run once so the profiling trace records real node events; an idle session
  // would leave the partition empty and totalNodes at zero.
  const auto& metadata = first.metadata();
  std::vector<std::vector<uint8_t>> buffers;
  std::vector<std::string> inputNames;
  std::vector<Tensor> inputs;
  buildInputs(metadata, buffers, inputNames, inputs, false);
  first.run(inputNames, inputs, {});

  // Before finishing, evidence is NotCollected rather than a final verdict.
  const auto before = first.executionEvidence();
  check(!before.empty(), "evidence carries the requested XNNPACK target");
  for (const auto& evidence : before) {
    check(evidence.state == EpExecutionState::NotCollected,
          "evidence is NotCollected before finishProfiling");
  }

  // finishProfiling is idempotent: a second call must not reread the trace.
  first.finishProfiling();
  const auto firstRead = first.executionEvidence();
  first.finishProfiling();
  const auto secondRead = first.executionEvidence();

  check(!firstRead.empty(), "evidence is populated after finishProfiling");
  check(firstRead.size() == before.size(), "evidence covers the same requested targets");
  for (const auto& item : firstRead) {
    check(item.provider == "XNNPACKExecutionProvider", "evidence names the canonical provider");
    check(item.totalNodes > 0, "node events are counted in the trace");
    if (item.state == EpExecutionState::CpuOnly || item.state == EpExecutionState::EpOnly ||
        item.state == EpExecutionState::Mixed) {
      check(item.reason.empty(), "a concrete placement verdict carries no reason");
    } else {
      check(!item.reason.empty(), "an unverified verdict carries a stable reason");
    }
  }
  check(secondRead.size() == firstRead.size(), "idempotent finish keeps the evidence set");
  for (std::size_t i = 0; i < firstRead.size(); ++i) {
    check(secondRead[i].state == firstRead[i].state &&
              secondRead[i].totalNodes == firstRead[i].totalNodes &&
              secondRead[i].attributedNodes == firstRead[i].attributedNodes &&
              secondRead[i].reason == firstRead[i].reason,
          "second readback does not change the recorded verdict");
  }

  // Move assignment must finish the overwritten session's profiling before the
  // old impl is replaced; the default move would drop the old impl and leave
  // its trace unread back.
  Session target(modelPath, SessionOptions{});
  target = std::move(first);
  check(!target.metadata().inputs.empty(), "moved-over session keeps its metadata");
}

void testRequiredQnn() {
  std::string modelPath = std::getenv("NITRO_ONNX_TEST_MODEL") != nullptr
                              ? std::getenv("NITRO_ONNX_TEST_MODEL")
                              : "";
  if (modelPath.empty()) {
    return;
  }

  bool qnnAvailable = false;
  for (const auto& provider : listProviders()) {
    if (provider.name == "QNNExecutionProvider") {
      qnnAvailable = provider.available;
    }
  }
  if (qnnAvailable) {
    return;
  }

  SessionOptions options;
  options.executionProviders = {{"qnn", true, {}}};
  check(throwsWithCode([&] { Session session(modelPath, options); },
                       Error::Code::ProviderUnavailable),
        "required unavailable provider fails with ProviderUnavailable");
}

// Real Session-level strict-mode cases (the policy-only checks live in
// testStrictModeOptions). Strict mode leaves CPU off the EP list, so a failing
// or unavailable provider must not be retried onto CPU.
void testStrictModeSession(const std::string& modelPath, const std::string& fixtureDir) {
  bool qnnAvailable = false;
  for (const auto& provider : listProviders()) {
    if (provider.name == "QNNExecutionProvider") {
      qnnAvailable = provider.available;
    }
  }

  SessionOptions strict;
  strict.sessionConfigEntries = {{"session.disable_cpu_ep_fallback", "1"}};

  if (!qnnAvailable) {
    // Required QNN unavailable on this device: creation must fail with
    // ProviderUnavailable at the append step, with no relaxed CPU retry.
    SessionOptions required = strict;
    required.executionProviders = {{"qnn", true, {}}};
    check(throwsWithCode([&] { Session session(modelPath, required); },
                         Error::Code::ProviderUnavailable),
          "strict required unavailable EP fails ProviderUnavailable");

    // Optional QNN unavailable in strict mode: the optional provider is skipped
    // and CPU is not re-added, so this CPU-only fixture must fail session
    // creation rather than be silently taken over by CPU. This is the expected
    // strict outcome. We do not read activeProviders() io attribution to prove
    // which nodes ran - that is not node-level partition evidence.
    SessionOptions optional = strict;
    optional.executionProviders = {{"qnn", false, {}}};
    check(throwsWithCodeAndMessage(
              [&] { Session session(modelPath, optional); },
              Error::Code::ModelLoadFailed, {"cpu", "fallback"}),
          "strict optional unavailable EP fails creation without CPU fallback");

    // Contrast: relaxed mode degrades an optional unavailable EP to CPU and the
    // session comes up; CPU is appended as the final fallback by relaxed policy.
    // activeProviders() records io-side attribution only and can be empty even
    // on CPU-only fallback, so this checks session health (metadata readable),
    // not that any node landed on CPU.
    SessionOptions relaxed;
    relaxed.executionProviders = {{"qnn", false, {}}};
    Session relaxedSession(modelPath, relaxed);
    check(relaxedSession.metadata().inputs.size() > 0,
          "relaxed optional unavailable EP session comes up");
  }
  if (qnnAvailable) {
    // qnnAvailable only gates on the presence probe: compiled-in, host
    // libraries locatable and fastrpc/skel present. It does not prove the HTP
    // backend initialized on this device. The MatMulInteger probe carries nodes
    // the QNN EP cannot take; in strict mode CPU fallback is disabled, so those
    // nodes must not be silently retried on CPU. Creation fails with
    // ModelLoadFailed (CPU fallback message) even though the append itself
    // succeeded. Not coverable on a CPU closure, where this branch skips.
    const std::string unsupportedPath = fixtureDir + "/ep_qnn_unsupported.onnx";
    if (fixtureDir.empty() || readFile(unsupportedPath).empty()) {
      std::printf("SKIP: strict QNN unsupported-node case (fixture missing)\n");
      return;
    }
    SessionOptions strictQnn = strict;
    strictQnn.executionProviders = {{"qnn", true, {}}};
    check(throwsWithCodeAndMessage(
              [&] { Session session(unsupportedPath, strictQnn); },
              Error::Code::ModelLoadFailed, {"cpu", "fallback"}),
          "strict QNN unsupported nodes fail without CPU fallback");
  }

  // Device-only gap still not coverable: strict + QNN init failure after append
  // (factory registered but backend HTP init fails). That needs a real QNN device
  // with a partial closure; the host/CPU-closure path above only exercises the
  // unavailable-append and CPU-takeover boundaries.
}

void testProviderValidation(const std::string& modelPath) {
  for (const char* bad : {"notqnn", "qnn_custom", "my_cpu_provider", "xnnpack_extra"}) {
    SessionOptions options;
    options.executionProviders = {{bad, false, {}}};
    check(throwsWithCode([&] { Session session(modelPath, options); },
                         Error::Code::InvalidArgument),
          std::string("unknown provider \"") + bad + "\" is rejected");
  }

  SessionOptions duplicate;
  duplicate.executionProviders = {{"cpu", false, {}}, {"CPUExecutionProvider", false, {}}};
  check(throwsWithCode([&] { Session session(modelPath, duplicate); },
                       Error::Code::InvalidArgument),
        "the same provider configured twice is rejected");

  SessionOptions invalidLevel;
  invalidLevel.optimization = static_cast<Optimization>(42);
  check(throwsWithCode([&] { Session session(modelPath, invalidLevel); },
                       Error::Code::InvalidArgument),
        "invalid optimization level is rejected");

  SessionOptions invalidSeverity;
  invalidSeverity.logSeverity = static_cast<LogSeverity>(42);
  check(throwsWithCode([&] { Session session(modelPath, invalidSeverity); },
                       Error::Code::InvalidArgument),
        "invalid log severity is rejected");

  Session session(modelPath, SessionOptions{});
  Session moved = std::move(session);
  check(throwsWithCode([&] { (void)session.metadata(); }, Error::Code::InvalidArgument),
        "moved-from session rejects metadata");
  check(!moved.metadata().inputs.empty(), "moved session still works");
}

void testXnnpack(const std::string& modelPath) {
  bool available = false;
  for (const auto& provider : listProviders()) {
    if (provider.name == "XNNPACKExecutionProvider") {
      available = provider.available;
    }
  }

  if (!available) {
    SessionOptions required;
    required.executionProviders = {{"xnnpack", true, {{"intra_op_num_threads", "2"}}}};
    check(throwsWithCode([&] { Session session(modelPath, required); },
                         Error::Code::ProviderUnavailable),
          "required unavailable XNNPACK fails with ProviderUnavailable");

    SessionOptions optional;
    optional.executionProviders = {{"xnnpack", false, {{"intra_op_num_threads", "2"}}}};
    Session fallback(modelPath, optional);
    const auto& providers = fallback.activeProviders();
    check(std::find(providers.begin(), providers.end(), std::string("CPUExecutionProvider")) !=
              providers.end(),
          "non-required XNNPACK falls back to CPU");
    return;
  }

  SessionOptions options;
  options.executionProviders = {{"xnnpack", true, {{"intra_op_num_threads", "2"}}}};
  Session session(modelPath, options);
  const auto& metadata = session.metadata();

  std::vector<std::vector<uint8_t>> buffers;
  std::vector<std::string> inputNames;
  std::vector<Tensor> inputs;
  buildInputs(metadata, buffers, inputNames, inputs, false);

  std::vector<Tensor> outputs = session.run(inputNames, inputs, {});
  check(outputs.size() == metadata.outputs.size(), "XNNPACK session returns all outputs");
  // XNNPACK is a CPU-side kernel optimizer and registers no independent
  // OrtEpDevice in ORT 1.28, so activeProviders() attribution may be empty
  // (operator-assignment-not-verified, see doc §2.2/§4.1); do not require it.
}

void testQnnOptionMutex() {
  // backend_type and backend_path are mutually exclusive in ORT's QNN EP.
  EpPreference conflict;
  conflict.name = "qnn";
  conflict.options = {{"backend_type", "htp"}, {"backend_path", "libQnnHtp.so"}};
  check(throwsWithCode([&] { detail::validateQnnOptions(conflict); }, Error::Code::InvalidArgument),
        "QNN backend_type + backend_path conflict is rejected");

  EpPreference byType;
  byType.name = "QNNExecutionProvider";
  byType.options = {{"backend_type", "htp"}};
  check(throwsWithCode([&] { detail::validateQnnOptions(byType); }, Error::Code::InvalidArgument) ==
                false,
        "QNN backend_type alone is accepted");

  EpPreference byPath;
  byPath.name = "qnn";
  byPath.options = {{"backend_path", "/vendor/lib64/libQnnHtp.so"}};
  check(throwsWithCode([&] { detail::validateQnnOptions(byPath); }, Error::Code::InvalidArgument) ==
                false,
        "QNN backend_path alone is accepted");

  EpPreference otherEp;
  otherEp.name = "xnnpack";
  otherEp.options = {{"backend_type", "htp"}, {"backend_path", "libQnnHtp.so"}};
  check(throwsWithCode([&] { detail::validateQnnOptions(otherEp); }, Error::Code::InvalidArgument) ==
                false,
        "non-QNN options are not checked for the QNN mutex");
}

void testPublicProbeProviderOptions() {
  // The public single-probe entry accepts EP options and canonicalizes the short
  // name; options (e.g. a QNN backend_path) reach the same availabilityFor the
  // append path uses, instead of being dropped by an empty probe argument.
  auto cpu = probeProvider("cpu", {});
  check(cpu.name == "CPUExecutionProvider", "public probe canonicalizes cpu");
  check(cpu.available, "public CPU probe reports available");

  auto qnn = probeProvider("qnn", {{"backend_path", "/vendor/lib64/libQnnHtp.so"}});
  check(qnn.name == "QNNExecutionProvider", "public probe canonicalizes qnn");

  // On macOS the name-based factory accepts the bare CoreML option keys, so
  // probing with ModelFormat or MLComputeUnits does not throw here. The iOS
  // legacy flags translation branch is TARGET_OS_IPHONE and is not exercised on
  // this macOS host.
  bool coreMlProbeThrew = false;
  try {
    probeProvider("coreml", {{"ModelFormat", "MLProgram"},
                             {"MLComputeUnits", "CPUAndNeuralEngine"}});
  } catch (...) {
    coreMlProbeThrew = true;
  }
  check(!coreMlProbeThrew, "CoreML probe does not throw on the macOS accepted options");

  bool threw = false;
  try {
    probeProvider("not-a-provider", {});
  } catch (...) {
    threw = true;
  }
  check(threw, "unknown provider name rejected by the public probe");
}

void testStrictModeOptions() {
  SessionOptions relaxed;
  check(!cpuFallbackDisabled(relaxed), "normal mode keeps CPU fallback enabled");

  SessionOptions strict;
  strict.sessionConfigEntries = {{"session.disable_cpu_ep_fallback", "1"}};
  check(cpuFallbackDisabled(strict), "disable_cpu_ep_fallback=1 selects strict mode");

  SessionOptions strictZero;
  strictZero.sessionConfigEntries = {{"session.disable_cpu_ep_fallback", "0"}};
  check(!cpuFallbackDisabled(strictZero), "disable_cpu_ep_fallback=0 is not strict");

  // Strict mode + explicit CPU EP is the configuration ORT rejects outright.
  SessionOptions strictCpu;
  strictCpu.sessionConfigEntries = {{"session.disable_cpu_ep_fallback", "1"}};
  strictCpu.executionProviders = {{"cpu", false, {}}};
  check(throwsWithCode([&] { detail::validateStrictCpuConflict(strictCpu); },
                       Error::Code::InvalidArgument),
        "strict mode with an explicit CPU EP is rejected");

  // Strict mode without CPU listed is a valid configuration (target EP only).
  SessionOptions strictOnly;
  strictOnly.sessionConfigEntries = {{"session.disable_cpu_ep_fallback", "1"}};
  strictOnly.executionProviders = {{"qnn", false, {}}};
  check(throwsWithCode([&] { detail::validateStrictCpuConflict(strictOnly); },
                       Error::Code::InvalidArgument) == false,
        "strict mode with a target EP only is accepted");

  // A failed strict-mode session must not be retried in a relaxed configuration.
  check(!detail::planFallback("Failed to initialize QNN backend", strictOnly, {}).retry,
        "strict mode never retries after dropping a provider");
}

void testExecutionClassification() {
  using detail::EpExecutionState;
  const std::string qnn = "QNNExecutionProvider";
  const std::string cpu = "CPUExecutionProvider";

  // Input/output attribution is not a node partition report, so none of these
  // snapshots may be promoted to CpuOnly / EpOnly / Mixed: every combination
  // stays AssignmentNotVerified until a node-level evidence source exists.
  check(detail::classifyExecution({cpu}, qnn) == EpExecutionState::AssignmentNotVerified,
        "target absent is not inferred cpu-only");
  check(detail::classifyExecution({qnn, cpu}, qnn) == EpExecutionState::AssignmentNotVerified,
        "target and CPU listed is not inferred mixed");
  check(detail::classifyExecution({qnn}, qnn) == EpExecutionState::AssignmentNotVerified,
        "target-only attribution stays assignment-not-verified");
  check(detail::classifyExecution({}, qnn) == EpExecutionState::AssignmentNotVerified,
        "empty attribution is assignment-not-verified");

  // String round-trip for the report layer.
  check(std::string(detail::toString(EpExecutionState::CpuOnly)) == "cpu-only",
        "cpu-only label");
  check(std::string(detail::toString(EpExecutionState::Mixed)) == "mixed",
        "mixed label");
  check(std::string(detail::toString(EpExecutionState::AssignmentNotVerified)) ==
            "operator-assignment-not-verified",
        "not-verified label");
}

void testNodePartitionClassification() {
  using detail::EpExecutionState;
  const std::string cpu = "CPUExecutionProvider";
  const std::string coreml = "CoreMLExecutionProvider";
  const std::string xnnpack = "XNNPACKExecutionProvider";

  const char* mixed = R"([
    {"cat":"Session","name":"session"},
    {"cat":"Node","args":{"provider":"CPUExecutionProvider","op_name":"ReduceMean","node_index":0}},
    {"cat":"Node","args":{"provider":"CoreMLExecutionProvider","op_name":"CoreML_0","node_index":1}}
  ])";
  detail::NodePartition mixedPart = detail::parseNodePartition(mixed);
  check(mixedPart.totalNodes() == 2, "only Node events are counted");
  const auto mixedCls = detail::classifyExecutionByNodes(mixedPart, coreml);
  check(mixedCls.state == EpExecutionState::Mixed, "target plus cpu is mixed");
  check(std::string(mixedCls.reason).empty(), "a concrete verdict carries no reason");

  const char* cpuOnly = R"([
    {"cat":"Node","args":{"provider":"CPUExecutionProvider"}},
    {"cat":"Node","args":{"provider":"CPUExecutionProvider"}}
  ])";
  const auto cpuOnlyCls = detail::classifyExecutionByNodes(detail::parseNodePartition(cpuOnly), coreml);
  check(cpuOnlyCls.state == EpExecutionState::CpuOnly, "target absent from nodes is cpu-only");
  check(std::string(cpuOnlyCls.reason).empty(), "a concrete verdict carries no reason");

  const char* epOnly = R"([
    {"cat":"Node","args":{"provider":"CoreMLExecutionProvider"}},
    {"cat":"Node","args":{"provider":"CoreMLExecutionProvider"}}
  ])";
  const auto epOnlyCls = detail::classifyExecutionByNodes(detail::parseNodePartition(epOnly), coreml);
  check(epOnlyCls.state == EpExecutionState::EpOnly, "target-only nodes is ep-only");
  check(std::string(epOnlyCls.reason).empty(), "a concrete verdict carries no reason");

  const auto emptyCls = detail::classifyExecutionByNodes(detail::parseNodePartition("[]"), coreml);
  check(emptyCls.state == EpExecutionState::AssignmentNotVerified,
        "empty trace stays assignment-not-verified");
  check(std::string(emptyCls.reason) == detail::kReasonNoNodeEvents, "empty trace reports no-node-events");

  // A graph wholly on another accelerator is not CPU-only: the target EP
  // being absent does not imply the CPU EP ran the nodes.
  const char* xnnpackOnly = R"([
    {"cat":"Node","args":{"provider":"XNNPACKExecutionProvider"}},
    {"cat":"Node","args":{"provider":"XNNPACKExecutionProvider"}},
    {"cat":"Node","args":{"provider":"XNNPACKExecutionProvider"}}
  ])";
  const auto xnnpackOnlyCls = detail::classifyExecutionByNodes(detail::parseNodePartition(xnnpackOnly), coreml);
  check(xnnpackOnlyCls.state == EpExecutionState::AssignmentNotVerified,
        "target absent but another accelerator ran is not cpu-only");
  check(std::string(xnnpackOnlyCls.reason) == detail::kReasonOtherNonCpuProvider,
        "another accelerator is attributed to the non-CPU reason");

  // Target plus a non-CPU accelerator is not the target+CPU Mixed case.
  const char* coremlPlusXnnpack = R"([
    {"cat":"Node","args":{"provider":"CoreMLExecutionProvider"}},
    {"cat":"Node","args":{"provider":"CoreMLExecutionProvider"}},
    {"cat":"Node","args":{"provider":"XNNPACKExecutionProvider"}}
  ])";
  const auto plusXnnpackCls = detail::classifyExecutionByNodes(detail::parseNodePartition(coremlPlusXnnpack), coreml);
  check(plusXnnpackCls.state == EpExecutionState::AssignmentNotVerified,
        "target plus another accelerator is not mixed-with-cpu");
  check(std::string(plusXnnpackCls.reason) == detail::kReasonOtherNonCpuProvider,
        "another accelerator is attributed to the non-CPU reason");

  // A Node event without a provider cannot be attributed, so 9/10 attributed
  // to the target must not be reported as ep-only.
  const char* unattributed = R"([
    {"cat":"Node","args":{"provider":"CoreMLExecutionProvider"}},
    {"cat":"Node","args":{"provider":"CoreMLExecutionProvider"}},
    {"cat":"Node"}
  ])";
  detail::NodePartition unattributedPart = detail::parseNodePartition(unattributed);
  check(unattributedPart.totalNodes() == 3, "unattributed nodes stay in the total");
  check(unattributedPart.unattributedNodes == 1, "unattributed node is counted");
  const auto unattributedCls = detail::classifyExecutionByNodes(unattributedPart, coreml);
  check(unattributedCls.state == EpExecutionState::AssignmentNotVerified,
        "one unattributed node keeps the partition unverified");
  check(std::string(unattributedCls.reason) == detail::kReasonUnattributedNodes,
        "unattributed nodes are reported as such");

  // ORT writes provider names with EP-specific casing (e.g. "XnnpackExecutionProvider"
  // for XNNPACK); the trace bucket must normalize to the canonical name before
  // comparison, otherwise target nodes fall into otherNodes and are misjudged.
  const char* mixedCase = R"([
    {"cat":"Node","args":{"provider":"CPUExecutionProvider"}},
    {"cat":"Node","args":{"provider":"XnnpackExecutionProvider"}},
    {"cat":"Node","args":{"provider":"XnnpackExecutionProvider"}}
  ])";
  const auto mixedCaseCls = detail::classifyExecutionByNodes(detail::parseNodePartition(mixedCase), xnnpack);
  check(mixedCaseCls.state == EpExecutionState::Mixed,
        "target casing variant plus cpu normalizes to mixed");
  check(std::string(mixedCaseCls.reason).empty(), "a concrete verdict carries no reason");

  // A provider the registry does not recognize cannot be attributed to any target.
  const char* unknownEp = R"([
    {"cat":"Node","args":{"provider":"CPUExecutionProvider"}},
    {"cat":"Node","args":{"provider":"SomeOtherExecutionProvider"}}
  ])";
  detail::NodePartition unknownPart = detail::parseNodePartition(unknownEp);
  check(unknownPart.unattributedNodes == 1, "unknown EP node is unattributed");
  const auto unknownCls = detail::classifyExecutionByNodes(unknownPart, xnnpack);
  check(unknownCls.state == EpExecutionState::AssignmentNotVerified,
        "unknown EP provider keeps the partition unverified");
  check(std::string(unknownCls.reason) == detail::kReasonUnattributedNodes,
        "an unknown provider is counted as unattributed");
}

// The iOS legacy CoreML factory takes a flags integer; ModelFormat is translated
// to that bit off-device here. The real append path feeds the parsed flags to
// OrtSessionOptionsAppendExecutionProvider_CoreML on iOS; this covers the
// translation the probe and append path share.
void testCoremlLegacyOptions() {
  // NeuralNetwork is the default format: accepted with no flags bit.
  auto neuralNet = detail::coremlLegacyFlags({{"ModelFormat", "NeuralNetwork"}});
  check(neuralNet.ok && neuralNet.flags == 0, "iOS accepts NeuralNetwork with flags 0");

  // MLProgram is accepted and sets only the CREATE_MLPROGRAM bit.
  auto mlProgram = detail::coremlLegacyFlags({{"ModelFormat", "MLProgram"}});
  check(mlProgram.ok, "iOS accepts MLProgram");
  check(mlProgram.flags == detail::kCoremlFlagCreateMlProgram,
        "MLProgram sets only the CREATE_MLPROGRAM flag");

  // Empty options are valid and map to the default flags.
  auto empty = detail::coremlLegacyFlags({});
  check(empty.ok && empty.flags == 0, "empty CoreML options accepted");

  // An unrecognized ModelFormat value is rejected, with the value in reason.
  auto badValue = detail::coremlLegacyFlags({{"ModelFormat", "Mixed"}});
  check(!badValue.ok && badValue.unsupported == "ModelFormat=Mixed",
        "unsupported ModelFormat value is rejected");

  // Any other legacy key is rejected rather than dropped.
  auto badKey = detail::coremlLegacyFlags({{"MLComputeUnits", "ALL"}});
  check(!badKey.ok && badKey.unsupported == "MLComputeUnits",
        "unsupported CoreML key is rejected");
}

// Runs one session over the fixture inputs and returns per-output (sum, L2)
// for the float32 outputs. Used to align a CoreML session against the CPU
// baseline; floating-point EP results are compared on a task-level tolerance,
// not bit equality.
struct OutputStat {
  double sum = 0.0;
  double l2 = 0.0;
  size_t values = 0;
};

std::vector<OutputStat> runStats(Session& session,
                                 const std::vector<std::string>& names,
                                 const std::vector<Tensor>& inputs) {
  std::vector<Tensor> outputs = session.run(names, inputs, {});
  std::vector<OutputStat> stats;
  stats.reserve(outputs.size());
  for (const Tensor& tensor : outputs) {
    OutputStat stat;
    if (tensor.dtype() != DType::Float32) {
      stats.push_back(stat);
      continue;
    }
    const size_t count = tensor.byteSize() / sizeof(float);
    const float* raw = static_cast<const float*>(tensor.data());
    for (size_t k = 0; k < count; ++k) {
      stat.sum += raw[k];
      stat.l2 += static_cast<double>(raw[k]) * raw[k];
    }
    stat.l2 = std::sqrt(stat.l2);
    stat.values = count;
    stats.push_back(stat);
  }
  return stats;
}

// Builds deterministic non-zero ramp float inputs borrowed from local
// buffers. fromData borrows the caller's memory, so the returned storage must
// outlive every run() call; the caller keeps it alive alongside tensors/names.
void buildRampInputs(const ModelMetadata& metadata,
                     std::vector<std::vector<uint8_t>>& storage,
                     std::vector<std::string>& names,
                     std::vector<Tensor>& inputs) {
  storage.reserve(metadata.inputs.size());
  names.reserve(metadata.inputs.size());
  inputs.reserve(metadata.inputs.size());
  for (const auto& info : metadata.inputs) {
    std::vector<int64_t> shape = info.shape;
    for (auto& dimension : shape) {
      if (dimension < 0) {
        dimension = 1;
      }
    }
    size_t elements = 1;
    for (int64_t dimension : shape) {
      elements *= static_cast<size_t>(dimension);
    }
    std::vector<uint8_t> buffer(elements * elementSize(info.dtype), 0);
    if (info.dtype == DType::Float32) {
      float* values = reinterpret_cast<float*>(buffer.data());
      for (size_t value = 0; value < elements; ++value) {
        const float factor = static_cast<float>(static_cast<int>(value) % 5 - 2);
        values[value] = factor * 0.25f;
      }
    }
    storage.push_back(std::move(buffer));
    names.push_back(info.name);
    inputs.push_back(
        Tensor::fromData(storage.back().data(), storage.back().size(), shape, info.dtype));
  }
}

void testCoremlHost(const std::string& fixtureDir) {
  // The public ProviderInfo collapses the build-vs-runtime split (no compiled
  // flag, see §12); `available` here can be false either because CoreML was not
  // compiled in or because the runtime gap applies on this host.
  bool available = false;
  for (const auto& provider : listProviders()) {
    if (provider.name == "CoreMLExecutionProvider") {
      available = provider.available;
    }
  }
  if (!available) {
    std::printf("SKIP: CoreML host probe (provider unavailable: not compiled or runtime gap)\n");
    return;
  }

  const std::string modelPath = fixtureDir + "/ep_supported.onnx";
  if (readFile(modelPath).empty()) {
    std::printf("SKIP: CoreML host probe (set NITRO_ONNX_TEST_FIXTURES)\n");
    return;
  }

  // CPU baseline.
  SessionOptions cpuOptions;
  Session cpuSession(modelPath, cpuOptions);

  std::vector<std::vector<uint8_t>> storage;
  std::vector<std::string> names;
  std::vector<Tensor> inputs;
  buildRampInputs(cpuSession.metadata(), storage, names, inputs);
  const auto cpuStats = runStats(cpuSession, names, inputs);

  // CoreML preference, optional so a device-level gap still degrades to CPU
  // instead of failing the host probe. The name-based append forwards the bare
  // CoreML option keys on macOS; MLComputeUnits=ALL only states which units
  // CoreML may use, it is not evidence of ANE execution (doc §2.3).
  SessionOptions cmOptions;
  cmOptions.executionProviders = {{"coreml", false, {{"MLComputeUnits", "ALL"}}}};
  Session cmSession(modelPath, cmOptions);

  // Separate borrowed buffers and tensors per session: an input OrtValue
  // borrows its caller's memory, and reusing one set across two sessions is
  // unsound.
  std::vector<std::vector<uint8_t>> cmStorage;
  std::vector<std::string> cmNames;
  std::vector<Tensor> cmInputs;
  buildRampInputs(cmSession.metadata(), cmStorage, cmNames, cmInputs);
  const auto cmStats = runStats(cmSession, cmNames, cmInputs);

  check(cpuStats.size() == cmStats.size(), "CoreML and CPU return the same output count");
  for (size_t index = 0; index < std::min(cpuStats.size(), cmStats.size()); ++index) {
    if (cpuStats[index].values == 0) {
      continue;
    }
    const double l2Rel = cpuStats[index].l2 > 1e-6
                            ? std::fabs(cpuStats[index].l2 - cmStats[index].l2) / cpuStats[index].l2
                            : 0.0;
    std::printf("CoreML host: output %zu values=%zu CPU L2=%.6f CoreML L2=%.6f rel=%.6f\n",
                index, cpuStats[index].values, cpuStats[index].l2, cmStats[index].l2, l2Rel);
    check(l2Rel <= 1e-3, "CoreML output aligns with the CPU baseline");
  }

  // Evidence boundary (measured on the 1.28 host dylib): this probe cannot tell
  // "CoreML attached and ran" apart from "silently degraded to CPU". Two gaps
  // keep it that way:
  //   1. CoreML's legacy factory predates the OrtEpDevice API, so it exposes no
  //      input/output device; activeProviders() comes back empty for the CoreML
  //      session even when the append succeeded.
  //   2. ORT's C API has no session-level list of appended execution providers,
  //      so there is no weaker "did the EP append" signal to assert on.
  // The output L2 alignment above holds for both cases and is not an ANE or
  // ep-only claim. Real attachment / node-partition evidence waits for the
  // provider observable plane (node-level partition report); do not add an
  // activeProviders-contains-CoreML assertion here — it would fail on this build.
  for (const auto& provider : cmSession.activeProviders()) {
    std::printf("CoreML host: active provider attributed: %s\n", provider.c_str());
  }
}

void testFixtureSuite(const std::string& fixtureDir) {
  // The EP-probe fixtures (supported / unsupported / mixed) plus the QNN
  // MatMulInteger probe all load and run on the CPU baseline. The partition into
  // target-EP vs CPU nodes is a device/EP concern; here we only verify the graphs
  // are valid and executable (the int8/int32 qnn probe is zero-filled on input).
  const std::vector<std::string> fixtures = {
      "ep_supported", "ep_unsupported", "ep_mixed", "ep_qnn_unsupported"};
  for (const auto& stem : fixtures) {
    const std::string path = fixtureDir + "/" + stem + ".onnx";
    SessionOptions options;
    Session session(path, options);
    const ModelMetadata& metadata = session.metadata();

    std::vector<std::vector<uint8_t>> buffers;
    std::vector<std::string> names;
    std::vector<Tensor> inputs;
    buildInputs(metadata, buffers, names, inputs, false);

    std::vector<Tensor> outputs = session.run(names, inputs, {});
    check(outputs.size() == metadata.outputs.size(),
          stem + " fixture returns all outputs");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    testDtypes();
    testTensorValidation();
    testBuffersOnly();
    testProviderList();
    testFallbackPolicy();
    testQnnOptionMutex();
    testPublicProbeProviderOptions();
    testStrictModeOptions();
    testExecutionClassification();
    testNodePartitionClassification();
    testCoremlLegacyOptions();

    const char* envModel = std::getenv("NITRO_ONNX_TEST_MODEL");
    const std::string modelPath = argc > 1 ? argv[1] : (envModel != nullptr ? envModel : "");
    const char* envFixtures = std::getenv("NITRO_ONNX_TEST_FIXTURES");
    const std::string fixtureDir = envFixtures != nullptr ? envFixtures : "";
    if (modelPath.empty()) {
      std::printf("SKIP: model tests (set NITRO_ONNX_TEST_MODEL or pass a model path)\n");
    } else {
      testModel(modelPath);
      testSessionProfilingAndMove(modelPath);
      testRequiredQnn();
      testStrictModeSession(modelPath, fixtureDir);
      testXnnpack(modelPath);
      testProviderValidation(modelPath);
    }

    if (!fixtureDir.empty()) {
      testFixtureSuite(fixtureDir);
      testCoremlHost(fixtureDir);
    } else {
      std::printf("SKIP: EP fixture suite (set NITRO_ONNX_TEST_FIXTURES)\n");
    }
  } catch (const std::exception& error) {
    std::fprintf(stderr, "FATAL: %s\n", error.what());
    return 2;
  }

  if (failures == 0) {
    std::printf("PASS\n");
    return 0;
  }
  std::fprintf(stderr, "%d check(s) failed\n", failures);
  return 1;
}
