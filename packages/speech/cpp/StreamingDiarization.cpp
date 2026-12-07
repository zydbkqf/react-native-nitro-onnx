// ------------------------------------------------------------------------------
// StreamingDiarization.cpp
// ------------------------------------------------------------------------------
#include "StreamingDiarization.hpp"

#include "AudioUtils.hpp"

namespace margelo::nitro::onnx::speech {

namespace {

std::vector<StreamingDiarizationSegment> toSegments(
    const std::vector<StreamingDiarizationSegmentNative>& native) {
  std::vector<StreamingDiarizationSegment> out;
  out.reserve(native.size());
  for (const auto& s : native) {
    out.emplace_back(static_cast<double>(s.startMs), static_cast<double>(s.endMs),
                     static_cast<double>(s.speaker));
  }
  return out;
}

}  // namespace

StreamingDiarization::StreamingDiarization() : HybridObject(TAG) {}

StreamingDiarization::~StreamingDiarization() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> StreamingDiarization::load(
    const StreamingDiarizationConfig& config) {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<StreamingDiarization>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

      StreamingDiarizationEngineConfig native;
      native.modelDir = config.modelDir;
      native.embeddingModel = config.embeddingModel;
      native.vadModel = config.vadModel.value_or("");
      native.threshold = static_cast<float>(config.threshold.value_or(0.7));
      native.minSilenceDuration = static_cast<float>(config.minSilenceDuration.value_or(0.5));
      native.minSpeechDuration = static_cast<float>(config.minSpeechDuration.value_or(0.25));
      native.minSegmentDuration = static_cast<float>(config.minSegmentDuration.value_or(0.3));
      native.numThreads = static_cast<int32_t>(config.numThreads.value_or(1));
      native.debug = config.debug.value_or(false);
      self->engine_.load(native);
    });
  } catch (...) {
    // The task never reached the pool: the turn has to be ended by hand,
    // or every later ticket waits for a turn that will never finish.
    loadOrder_.skip(ticket);
    throw;
  }
}

bool StreamingDiarization::isLoaded() {
  return engine_.isLoaded();
}

double StreamingDiarization::getSampleRate() {
  return static_cast<double>(engine_.getSampleRate());
}

std::shared_ptr<Promise<std::vector<StreamingDiarizationSegment>>>
StreamingDiarization::acceptWaveform(const std::shared_ptr<ArrayBuffer>& samples) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<std::vector<StreamingDiarizationSegment>>::async(
      [self = shared_cast<StreamingDiarization>(), floatSamples]() {
        return toSegments(self->engine_.accept(floatSamples));
      });
}

std::shared_ptr<Promise<std::vector<StreamingDiarizationSegment>>> StreamingDiarization::flush() {
  return Promise<std::vector<StreamingDiarizationSegment>>::async(
      [self = shared_cast<StreamingDiarization>()]() { return toSegments(self->engine_.flush()); });
}

double StreamingDiarization::getSpeakerCount() {
  return static_cast<double>(engine_.speakerCount());
}

std::shared_ptr<Promise<void>> StreamingDiarization::reset() {
  return Promise<void>::async([self = shared_cast<StreamingDiarization>()]() { self->engine_.reset(); });
}

std::shared_ptr<Promise<void>> StreamingDiarization::unload() {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<StreamingDiarization>(), ticket]() {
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
