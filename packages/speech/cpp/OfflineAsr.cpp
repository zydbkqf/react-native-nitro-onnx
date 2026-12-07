// ------------------------------------------------------------------------------
// OfflineAsr.cpp
// ------------------------------------------------------------------------------
#include "OfflineAsr.hpp"

#include "AudioUtils.hpp"

#include <optional>

namespace margelo::nitro::onnx::speech {

namespace {

AsrResult toAsrResult(const AsrEngineResult& native) {
  std::vector<double> timestamps;
  timestamps.reserve(native.timestamps.size());
  for (float t : native.timestamps) {
    timestamps.push_back(static_cast<double>(t));
  }
  return AsrResult(
      native.text,
      std::optional<double>(static_cast<double>(native.score)),
      std::optional<double>(static_cast<double>(native.startMs)),
      std::optional<double>(static_cast<double>(native.endMs)),
      timestamps.empty() ? std::nullopt : std::optional<std::vector<double>>(timestamps),
      native.json.empty() ? std::nullopt : std::optional<std::string>(native.json));
}

}  // namespace

OfflineAsr::OfflineAsr() : HybridObject(TAG) {}

OfflineAsr::~OfflineAsr() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> OfflineAsr::load(const AsrModelConfig& config) {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<OfflineAsr>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

      AsrEngineConfig native;
      native.type = config.type;
      native.modelDir = config.modelDir;
      native.tokensPath = config.tokensPath;
      native.whisperEncoder = config.whisperEncoder.value_or("");
      native.whisperDecoder = config.whisperDecoder.value_or("");
      native.encoder = config.encoder.value_or("");
      native.decoder = config.decoder.value_or("");
      native.joiner = config.joiner.value_or("");
      native.model = config.model.value_or("");
      native.config = config.config.value_or("");
      native.numThreads = static_cast<int32_t>(config.numThreads.value_or(2));
      native.decodingMethod = config.decodingMethod.value_or("greedy_search");
      native.maxActivePaths = static_cast<int32_t>(config.maxActivePaths.value_or(4));
      native.language = config.language.value_or("en");
      native.useItn = config.useItn.value_or(true);
      native.hotwordsFile = config.hotwordsFile.value_or("");
      native.hotwordsBuf = config.hotwordsBuf.value_or("");
      native.hotwordsScore = static_cast<float>(config.hotwordsScore.value_or(1.5));
      native.ruleFsts = config.ruleFsts.value_or("");
      native.ruleFars = config.ruleFars.value_or("");
      native.debug = config.debug.value_or(false);
      native.qnnBackendLib = config.qnnBackendLib.value_or("");
      native.qnnSystemLib = config.qnnSystemLib.value_or("");
      // Accelerator providers are opt-in: "qnn" (built with -DQNN_ROOT),
      // "nnapi" (built with the NNAPI variant), "coreml" (Apple). The default
      // stays "cpu" — measure before enabling an accelerator.
      native.provider = config.provider.value_or("cpu");
      self->engine_.load(native);
    });
  } catch (...) {
    // The task never reached the pool: the turn has to be ended by hand,
    // or every later ticket waits for a turn that will never finish.
    loadOrder_.skip(ticket);
    throw;
  }
}

bool OfflineAsr::isLoaded() {
  return engine_.isLoaded();
}

std::shared_ptr<Promise<AsrResult>> OfflineAsr::recognize(
    const std::shared_ptr<ArrayBuffer>& samples) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<AsrResult>::async([self = shared_cast<OfflineAsr>(), floatSamples]() {
    return toAsrResult(self->engine_.recognize(floatSamples));
  });
}

std::shared_ptr<Promise<AsrResult>> OfflineAsr::recognizeFile(const std::string& path) {
  return Promise<AsrResult>::async(
      [self = shared_cast<OfflineAsr>(), path]() { return toAsrResult(self->engine_.recognizeFile(path)); });
}

std::shared_ptr<Promise<AsrResult>> OfflineAsr::recognizeWithHotwords(
    const std::shared_ptr<ArrayBuffer>& samples, const std::string& hotwords) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<AsrResult>::async([self = shared_cast<OfflineAsr>(), floatSamples, hotwords]() {
    return toAsrResult(self->engine_.recognizeWithHotwords(floatSamples, hotwords));
  });
}

std::shared_ptr<Promise<std::vector<AsrResult>>> OfflineAsr::recognizeBatch(
    const std::vector<std::shared_ptr<ArrayBuffer>>& samples,
    const std::optional<std::string>& hotwords) {
  if (samples.empty()) {
    throw std::invalid_argument("recognizeBatch needs at least one buffer");
  }
  // Copy every buffer on the JS thread: Promise::async runs on a background
  // pool where hybrid-held ArrayBuffers must not be touched.
  std::vector<std::vector<float>> pcmList;
  pcmList.reserve(samples.size());
  for (const auto& buffer : samples) {
    if (buffer == nullptr) {
      throw std::invalid_argument("recognizeBatch received a null buffer");
    }
    pcmList.push_back(bytesToFloatVector(buffer->data(), buffer->size()));
  }
  const std::string hw = hotwords.value_or("");

  return Promise<std::vector<AsrResult>>::async(
      [self = shared_cast<OfflineAsr>(), pcmList = std::move(pcmList), hw]() {
        const auto native = self->engine_.recognizeBatch(pcmList, hw);
        std::vector<AsrResult> results;
        results.reserve(native.size());
        for (const auto& item : native) {
          results.push_back(toAsrResult(item));
        }
        return results;
      });
}

std::shared_ptr<Promise<void>> OfflineAsr::unload() {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<OfflineAsr>(), ticket]() {
      // An unload waits for the load issued before it; see LoadOrder.
      auto turn = self->loadOrder_.wait(ticket);
      self->engine_.unload();
    });
  } catch (...) {
    // The task never reached the pool: the turn has to be ended by hand,
    // or every later ticket waits for a turn that will never finish.
    loadOrder_.skip(ticket);
    throw;
  }
}

}  // namespace margelo::nitro::onnx::speech
