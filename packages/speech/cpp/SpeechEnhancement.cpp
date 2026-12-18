// ------------------------------------------------------------------------------
// SpeechEnhancement.cpp
// ------------------------------------------------------------------------------
#include "SpeechEnhancement.hpp"

#include "AudioUtils.hpp"

#include "ProviderSupport.hpp"

namespace margelo::nitro::onnx::speech {

namespace {

EnhancedAudio toEnhancedAudio(const SpeechEnhancementEngineAudio& native) {
  std::vector<uint8_t> bytes = floatVectorToBytes(native.samples);
  return EnhancedAudio(
      ArrayBuffer::move(std::move(bytes)),
      static_cast<double>(native.sampleRate),
      static_cast<double>(samplesToMs(static_cast<int32_t>(native.samples.size()))));
}

}  // namespace

SpeechEnhancement::SpeechEnhancement() : HybridObject(TAG) {}

SpeechEnhancement::~SpeechEnhancement() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> SpeechEnhancement::load(const SpeechEnhancementConfig& config) {
  return loadOrder_.submit([self = shared_cast<SpeechEnhancement>(), config]() {
    SpeechEnhancementEngineConfig native;
    native.modelDir = config.modelDir;
    native.model = config.model;
    switch (config.denoiserType.value_or(DenoiserType::GTCRN)) {
      case DenoiserType::GTCRN:
        native.type = DenoiserEngineType::GTCRN;
        break;
      case DenoiserType::DPDFNET:
        native.type = DenoiserEngineType::DPDFNET;
        break;
      case DenoiserType::VOXLOCK:
        native.type = DenoiserEngineType::VOXLOCK;
        break;
    }
    native.attenuationLimitDb = static_cast<float>(config.attenuationLimitDb.value_or(0.0));
    native.enrollModel = config.enrollModel.value_or("");
    native.chunkModel = config.chunkModel.value_or("");
    native.voiceSamplePath = config.voiceSamplePath.value_or("");
    native.numThreads = static_cast<int32_t>(config.numThreads.value_or(1));
    native.debug = config.debug.value_or(false);
    native.provider = nitro_onnx::providerToString(config.provider.value_or(margelo::nitro::onnx::speech::SpeechProvider::CPU));
    self->engine_.load(native);
  });
}

bool SpeechEnhancement::isLoaded() {
  return engine_.isLoaded();
}

double SpeechEnhancement::getSampleRate() {
  return static_cast<double>(engine_.getSampleRate());
}

std::shared_ptr<Promise<EnhancedAudio>> SpeechEnhancement::denoise(
    const std::shared_ptr<ArrayBuffer>& samples) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<EnhancedAudio>::async([self = shared_cast<SpeechEnhancement>(), floatSamples]() {
    return toEnhancedAudio(self->engine_.denoise(floatSamples));
  });
}

std::shared_ptr<Promise<EnhancedAudio>> SpeechEnhancement::denoiseFile(
    const std::string& path, const std::optional<AudioReadLimits>& limits) {
  const ReadLimits resolved = resolveReadLimits(limits);
  return Promise<EnhancedAudio>::async([self = shared_cast<SpeechEnhancement>(), path, resolved]() {
    return toEnhancedAudio(self->engine_.denoiseFile(path, resolved));
  });
}

double SpeechEnhancement::getFrameShiftInSamples() {
  return static_cast<double>(engine_.getFrameShiftInSamples());
}

std::shared_ptr<Promise<EnhancedAudio>> SpeechEnhancement::processChunk(
    const std::shared_ptr<ArrayBuffer>& samples) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<EnhancedAudio>::async([self = shared_cast<SpeechEnhancement>(), floatSamples]() {
    return toEnhancedAudio(self->engine_.processChunk(floatSamples));
  });
}

std::shared_ptr<Promise<EnhancedAudio>> SpeechEnhancement::flush() {
  return Promise<EnhancedAudio>::async([self = shared_cast<SpeechEnhancement>()]() {
    return toEnhancedAudio(self->engine_.flush());
  });
}

std::shared_ptr<Promise<void>> SpeechEnhancement::setVoiceSample(
    const std::shared_ptr<ArrayBuffer>& samples, std::optional<double> sampleRate) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  const int32_t rate = static_cast<int32_t>(sampleRate.value_or(16000));
  return Promise<void>::async(
      [self = shared_cast<SpeechEnhancement>(), floatSamples = std::move(floatSamples), rate]() {
        self->engine_.setVoiceSample(floatSamples, rate);
      });
}

std::shared_ptr<Promise<void>> SpeechEnhancement::setVoiceSampleFile(
    const std::string& path, const std::optional<AudioReadLimits>& limits) {
  const ReadLimits resolved = resolveReadLimits(limits);
  return Promise<void>::async([self = shared_cast<SpeechEnhancement>(), path, resolved]() {
    self->engine_.setVoiceSampleFromFile(path, resolved);
  });
}

std::shared_ptr<Promise<void>> SpeechEnhancement::reset() {
  return Promise<void>::async([self = shared_cast<SpeechEnhancement>()]() { self->engine_.reset(); });
}

std::shared_ptr<Promise<void>> SpeechEnhancement::unload() {
  return loadOrder_.submit([self = shared_cast<SpeechEnhancement>()]() {
    self->engine_.unload();
  });
}

}  // namespace margelo::nitro::onnx::speech
