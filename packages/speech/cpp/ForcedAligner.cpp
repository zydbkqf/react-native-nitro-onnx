// ------------------------------------------------------------------------------
// ForcedAligner.cpp
// ------------------------------------------------------------------------------
#include "ForcedAligner.hpp"

#include "AudioUtils.hpp"

namespace margelo::nitro::onnx::speech {

namespace {

ForcedAlignmentResult toForcedAlignmentResult(const ForcedAlignmentResultNative& native) {
  std::vector<ForcedAlignmentTier> tiers;
  tiers.reserve(native.tiers.size());
  for (const auto& t : native.tiers) {
    std::vector<ForcedAlignmentInterval> intervals;
    intervals.reserve(t.intervals.size());
    for (const auto& iv : t.intervals) {
      intervals.emplace_back(static_cast<double>(iv.start), static_cast<double>(iv.end), iv.text);
    }
    tiers.emplace_back(t.name, std::move(intervals));
  }
  return ForcedAlignmentResult(static_cast<double>(native.duration), native.textgrid,
                               std::move(tiers));
}

}  // namespace

ForcedAligner::ForcedAligner() : HybridObject(TAG) {}

ForcedAligner::~ForcedAligner() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> ForcedAligner::load(const ForcedAlignerConfig& config) {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<ForcedAligner>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

      ForcedAlignerEngineConfig native;
      native.modelDir = config.modelDir;
      native.lexicon = config.lexicon;
      native.beam = static_cast<float>(config.beam.value_or(0.0));
      native.retryBeam = static_cast<float>(config.retryBeam.value_or(0.0));
      native.transitionScale = static_cast<float>(config.transitionScale.value_or(0.0));
      native.selfLoopScale = static_cast<float>(config.selfLoopScale.value_or(0.0));
      native.acousticScale = static_cast<float>(config.acousticScale.value_or(0.0));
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

bool ForcedAligner::isLoaded() {
  return engine_.isLoaded();
}

double ForcedAligner::getSampleRate() {
  return static_cast<double>(engine_.getSampleRate());
}

std::shared_ptr<Promise<ForcedAlignmentResult>> ForcedAligner::align(
    const std::shared_ptr<ArrayBuffer>& samples, const std::string& text) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<ForcedAlignmentResult>::async(
      [self = shared_cast<ForcedAligner>(), floatSamples, text]() {
        return toForcedAlignmentResult(self->engine_.align(floatSamples, text));
      });
}

std::shared_ptr<Promise<ForcedAlignmentResult>> ForcedAligner::alignFile(const std::string& path,
                                                                         const std::string& text) {
  return Promise<ForcedAlignmentResult>::async(
      [self = shared_cast<ForcedAligner>(), path, text]() {
        return toForcedAlignmentResult(self->engine_.alignFile(path, text));
      });
}

std::shared_ptr<Promise<void>> ForcedAligner::unload() {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<ForcedAligner>(), ticket]() {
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
