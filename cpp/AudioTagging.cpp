// ------------------------------------------------------------------------------
// AudioTagging.cpp
// ------------------------------------------------------------------------------
#include "AudioTagging.hpp"

#include "AudioUtils.hpp"

#include <stdexcept>
#include <utility>

namespace margelo::nitro::onnx::speech {

namespace {

std::vector<AudioTaggingEvent> toEvents(const std::vector<AudioTaggingEngineEvent>& native) {
  std::vector<AudioTaggingEvent> events;
  events.reserve(native.size());
  for (const auto& e : native) {
    events.push_back(AudioTaggingEvent(e.name, static_cast<double>(e.index),
                                       static_cast<double>(e.prob)));
  }
  return events;
}

int32_t toTopK(const std::optional<double>& topK) {
  if (!topK.has_value()) {
    return -1;
  }
  const double v = topK.value();
  if (!(v == v) || v < -1.0 || v > 100000.0) {
    throw std::invalid_argument("topK must be -1 or a non-negative number");
  }
  return static_cast<int32_t>(v);
}

}  // namespace

AudioTagging::AudioTagging() : HybridObject(TAG) {}

AudioTagging::~AudioTagging() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> AudioTagging::load(const AudioTaggingConfig& config) {
  return Promise<void>::async([self = shared_cast<AudioTagging>(), config]() {
    AudioTaggingEngineConfig native;
    native.modelDir = config.modelDir;
    native.zipformerModel = config.zipformerModel.value_or("");
    native.cedModel = config.cedModel.value_or("");
    native.labelsPath = config.labelsPath;
    native.topK = static_cast<int32_t>(config.topK.value_or(5.0));
    native.numThreads = static_cast<int32_t>(config.numThreads.value_or(1.0));
    native.debug = config.debug.value_or(false);
    native.provider = config.provider.value_or("cpu");
    self->engine_.load(native);
  });
}

bool AudioTagging::isLoaded() {
  return engine_.isLoaded();
}

std::shared_ptr<Promise<std::vector<AudioTaggingEvent>>> AudioTagging::tag(
    const std::shared_ptr<ArrayBuffer>& samples, std::optional<double> topK) {
  auto pcm = bytesToFloatVector(samples->data(), samples->size());
  const int32_t k = toTopK(topK);
  return Promise<std::vector<AudioTaggingEvent>>::async(
      [self = shared_cast<AudioTagging>(), pcm = std::move(pcm), k]() {
        return toEvents(self->engine_.tag(pcm, k));
      });
}

std::shared_ptr<Promise<std::vector<AudioTaggingEvent>>> AudioTagging::tagFile(
    const std::string& path, std::optional<double> topK) {
  const int32_t k = toTopK(topK);
  return Promise<std::vector<AudioTaggingEvent>>::async(
      [self = shared_cast<AudioTagging>(), path, k]() {
        return toEvents(self->engine_.tagFile(path, k));
      });
}

std::shared_ptr<Promise<void>> AudioTagging::unload() {
  return Promise<void>::async([self = shared_cast<AudioTagging>()]() { self->engine_.unload(); });
}

}  // namespace margelo::nitro::onnx::speech
