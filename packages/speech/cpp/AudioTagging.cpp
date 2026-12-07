// ------------------------------------------------------------------------------
// AudioTagging.cpp
// ------------------------------------------------------------------------------
#include "AudioTagging.hpp"

#include "AudioUtils.hpp"

#include <climits>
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

/**
 * Validates a caller-supplied topK and converts it to what sherpa expects on
 * the per-call path.
 *
 * sherpa reads `top_k < 0` as "use the value from the config", and clamps
 * `top_k > num_event_classes`. It has no "all labels" value of its own, so the
 * documented `-1` is mapped to INT32_MAX here: the clamp then returns every
 * label. Missing topK keeps that same "use the config default" meaning.
 */
int32_t toTopK(const std::optional<double>& topK) {
  if (!topK.has_value()) {
    return -1;
  }
  const double v = topK.value();
  if (!(v == v)) {
    throw std::invalid_argument("topK must be a number");
  }
  if (v == -1.0) {
    return INT32_MAX;
  }
  if (v < 1.0) {
    // 0 and the other negatives would either return nothing or be swallowed
    // as "use the config default", both of which contradict the spec.
    throw std::invalid_argument("topK must be -1 (all labels) or a positive number");
  }
  if (v > 100000.0) {
    throw std::invalid_argument("topK is too large");
  }
  return static_cast<int32_t>(v);
}

/**
 * Same rules as toTopK, applied to the config value, which sherpa validates
 * at creation time (`top_k >= 1`). `-1` is rewritten to INT32_MAX so that an
 * "all labels" default is legal there too.
 */
int32_t toConfigTopK(const std::optional<double>& topK) {
  if (!topK.has_value()) {
    return 5;
  }
  const double v = topK.value();
  if (!(v == v)) {
    throw std::invalid_argument("topK must be a number");
  }
  if (v == -1.0) {
    return INT32_MAX;
  }
  if (v < 1.0 || v > 100000.0) {
    throw std::invalid_argument("topK must be -1 (all labels) or a positive number");
  }
  return static_cast<int32_t>(v);
}

}  // namespace

AudioTagging::AudioTagging() : HybridObject(TAG) {}

AudioTagging::~AudioTagging() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> AudioTagging::load(const AudioTaggingConfig& config) {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<AudioTagging>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

      AudioTaggingEngineConfig native;
      native.modelDir = config.modelDir;
      native.zipformerModel = config.zipformerModel.value_or("");
      native.cedModel = config.cedModel.value_or("");
      native.labelsPath = config.labelsPath;
      native.topK = toConfigTopK(config.topK);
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
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<AudioTagging>(), ticket]() {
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
