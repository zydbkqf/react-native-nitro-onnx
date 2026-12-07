// ------------------------------------------------------------------------------
// SpeechEnhancement.cpp
// ------------------------------------------------------------------------------
#include "SpeechEnhancement.hpp"

#include "AudioUtils.hpp"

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
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<SpeechEnhancement>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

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

std::shared_ptr<Promise<EnhancedAudio>> SpeechEnhancement::denoiseFile(const std::string& path) {
  return Promise<EnhancedAudio>::async([self = shared_cast<SpeechEnhancement>(), path]() {
    return toEnhancedAudio(self->engine_.denoiseFile(path));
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

std::shared_ptr<Promise<void>> SpeechEnhancement::setVoiceSampleFile(const std::string& path) {
  return Promise<void>::async(
      [self = shared_cast<SpeechEnhancement>(), path]() { self->engine_.setVoiceSampleFromFile(path); });
}

std::shared_ptr<Promise<void>> SpeechEnhancement::reset() {
  return Promise<void>::async([self = shared_cast<SpeechEnhancement>()]() { self->engine_.reset(); });
}

std::shared_ptr<Promise<void>> SpeechEnhancement::unload() {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<SpeechEnhancement>(), ticket]() {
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
