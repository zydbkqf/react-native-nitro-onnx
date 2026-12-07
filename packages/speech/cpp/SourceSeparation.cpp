// ------------------------------------------------------------------------------
// SourceSeparation.cpp
// ------------------------------------------------------------------------------
#include "SourceSeparation.hpp"

#include "AudioUtils.hpp"

#include <NitroModules/ArrayBuffer.hpp>

#include <cmath>
#include <stdexcept>
#include <utility>

namespace margelo::nitro::onnx::speech {

namespace {

std::vector<float> copyChannel(const std::shared_ptr<ArrayBuffer>& buffer, size_t index) {
  if (buffer == nullptr) {
    throw std::invalid_argument("separate() got a null channel at index " +
                                std::to_string(index));
  }
  return bytesToFloatVector(buffer->data(), buffer->size());
}

SourceSeparationStem toStem(const SourceSeparationEngineStem& native) {
  SourceSeparationStem stem;
  stem.numSamples = static_cast<double>(native.numSamples);
  stem.channels.reserve(native.channels.size());
  for (const auto& ch : native.channels) {
    stem.channels.push_back(ArrayBuffer::move(floatVectorToBytes(ch)));
  }
  return stem;
}

SourceSeparationResult toResult(const SourceSeparationEngineResult& native) {
  SourceSeparationResult result;
  result.sampleRate = static_cast<double>(native.sampleRate);
  result.numChannels = static_cast<double>(native.numChannels);
  result.stems.reserve(native.stems.size());
  for (const auto& s : native.stems) {
    result.stems.push_back(toStem(s));
  }
  return result;
}

}  // namespace

SourceSeparation::SourceSeparation() : HybridObject(TAG) {}

SourceSeparation::~SourceSeparation() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> SourceSeparation::load(const SourceSeparationConfig& config) {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<SourceSeparation>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

      SourceSeparationEngineConfig native;
      native.modelDir = config.modelDir;
      native.spleeterVocals = config.spleeterVocals.value_or("");
      native.spleeterAccompaniment = config.spleeterAccompaniment.value_or("");
      native.uvrModel = config.uvrModel.value_or("");
      native.numThreads = static_cast<int32_t>(config.numThreads.value_or(1.0));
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

bool SourceSeparation::isLoaded() {
  return engine_.isLoaded();
}

double SourceSeparation::getOutputSampleRate() {
  return static_cast<double>(engine_.outputSampleRate());
}

double SourceSeparation::getNumStems() {
  return static_cast<double>(engine_.numStems());
}

std::shared_ptr<Promise<SourceSeparationResult>> SourceSeparation::separate(
    const std::vector<std::shared_ptr<ArrayBuffer>>& channels, double sampleRate) {
  if (!(sampleRate == sampleRate) || sampleRate <= 0.0 || sampleRate > 384000.0) {
    throw std::invalid_argument("separate() needs a positive sampleRate");
  }
  std::vector<std::vector<float>> pcm;
  pcm.reserve(channels.size());
  for (size_t i = 0; i < channels.size(); ++i) {
    pcm.push_back(copyChannel(channels[i], i));
  }
  const int32_t sr = static_cast<int32_t>(std::lround(sampleRate));
  return Promise<SourceSeparationResult>::async(
      [self = shared_cast<SourceSeparation>(), pcm = std::move(pcm), sr]() {
        return toResult(self->engine_.separate(pcm, sr));
      });
}

std::shared_ptr<Promise<void>> SourceSeparation::unload() {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<SourceSeparation>(), ticket]() {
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
