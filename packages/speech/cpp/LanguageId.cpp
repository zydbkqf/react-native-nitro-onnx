// ------------------------------------------------------------------------------
// LanguageId.cpp
// ------------------------------------------------------------------------------
#include "LanguageId.hpp"

#include "AudioUtils.hpp"

#include "ProviderSupport.hpp"

namespace margelo::nitro::onnx::speech {

LanguageId::LanguageId() : HybridObject(TAG) {}

LanguageId::~LanguageId() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> LanguageId::load(const LanguageIdConfig& config) {
  return loadOrder_.submit([self = shared_cast<LanguageId>(), config]() {
    LanguageIdEngineConfig native;
    native.modelDir = config.modelDir;
    native.whisperEncoder = config.whisperEncoder;
    native.whisperDecoder = config.whisperDecoder;
    native.numThreads = static_cast<int32_t>(config.numThreads.value_or(1));
    native.debug = config.debug.value_or(false);
    native.provider = nitro_onnx::providerToString(config.provider.value_or(margelo::nitro::onnx::speech::SpeechProvider::CPU));
    self->engine_.load(native);
  });
}

bool LanguageId::isLoaded() {
  return engine_.isLoaded();
}

std::shared_ptr<Promise<LanguageIdResult>> LanguageId::identify(
    const std::shared_ptr<ArrayBuffer>& samples) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<LanguageIdResult>::async([self = shared_cast<LanguageId>(), floatSamples]() {
    return LanguageIdResult(self->engine_.identify(floatSamples));
  });
}

std::shared_ptr<Promise<LanguageIdResult>> LanguageId::identifyFile(
    const std::string& path, const std::optional<AudioReadLimits>& limits) {
  const ReadLimits resolved = resolveReadLimits(limits);
  return Promise<LanguageIdResult>::async([self = shared_cast<LanguageId>(), path, resolved]() {
    return LanguageIdResult(self->engine_.identifyFile(path, resolved));
  });
}

std::shared_ptr<Promise<void>> LanguageId::unload() {
  return loadOrder_.submit([self = shared_cast<LanguageId>()]() {
    self->engine_.unload();
  });
}

}  // namespace margelo::nitro::onnx::speech
