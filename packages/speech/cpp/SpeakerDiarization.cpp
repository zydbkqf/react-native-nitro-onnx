// ------------------------------------------------------------------------------
// SpeakerDiarization.cpp
// ------------------------------------------------------------------------------
#include "SpeakerDiarization.hpp"

#include "AudioUtils.hpp"

namespace margelo::nitro::onnx::speech {

namespace {

/** Forwards diarization chunk progress into JS. */
class ProgressBridge final : public DiarizationProgressListener {
 public:
  explicit ProgressBridge(SpeakerDiarization* self) : self_(self) {}

  void onProgress(int32_t processedChunks, int32_t totalChunks) override {
    auto callback = self_->getOnProgress();
    if (!callback.has_value()) {
      return;
    }
    callback.value()(static_cast<double>(processedChunks), static_cast<double>(totalChunks));
  }

 private:
  SpeakerDiarization* self_;
};

DiarizationResult toDiarizationResult(const SpeakerDiarizationEngineResult& native) {
  std::vector<DiarizationSegment> segments;
  segments.reserve(native.segments.size());
  for (const auto& s : native.segments) {
    // The C API reports -2 for "confidence unavailable"; surface that as undefined.
    std::optional<double> confidence;
    if (s.confidence > -1.5f) {
      confidence = static_cast<double>(s.confidence);
    }
    segments.emplace_back(
        static_cast<double>(s.startMs),
        static_cast<double>(s.endMs),
        static_cast<double>(s.speaker),
        confidence);
  }
  return DiarizationResult(static_cast<double>(native.numSpeakers), std::move(segments));
}

}  // namespace

SpeakerDiarization::SpeakerDiarization() : HybridObject(TAG) {}

SpeakerDiarization::~SpeakerDiarization() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> SpeakerDiarization::load(const SpeakerDiarizationConfig& config) {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<SpeakerDiarization>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

      SpeakerDiarizationEngineConfig native;
      native.modelDir = config.modelDir;
      native.segmentationModel = config.segmentationModel;
      native.embeddingModel = config.embeddingModel;
      native.numClusters = static_cast<int32_t>(config.numClusters.value_or(0));
      native.threshold = static_cast<float>(config.threshold.value_or(0.5));
      native.minDurationOn = static_cast<float>(config.minDurationOn.value_or(0.3));
      native.minDurationOff = static_cast<float>(config.minDurationOff.value_or(0.5));
      native.computeConfidence = config.computeConfidence.value_or(true);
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

bool SpeakerDiarization::isLoaded() {
  return engine_.isLoaded();
}

std::optional<std::function<void(double, double)>> SpeakerDiarization::getOnProgress() {
  std::lock_guard<std::mutex> lock(callbackMutex_);
  return onProgress_;
}

void SpeakerDiarization::setOnProgress(
    const std::optional<std::function<void(double, double)>>& onProgress) {
  std::lock_guard<std::mutex> lock(callbackMutex_);
  onProgress_ = onProgress;
}

double SpeakerDiarization::getSampleRate() {
  return static_cast<double>(engine_.getSampleRate());
}

std::shared_ptr<Promise<DiarizationResult>> SpeakerDiarization::process(
    const std::shared_ptr<ArrayBuffer>& samples) {
  auto floatSamples = bytesToFloatVector(samples->data(), samples->size());
  return Promise<DiarizationResult>::async([self = shared_cast<SpeakerDiarization>(), floatSamples]() {
    ProgressBridge bridge(self.get());
    const bool wantsProgress = self->getOnProgress().has_value();
    return toDiarizationResult(
        self->engine_.process(floatSamples, wantsProgress ? &bridge : nullptr));
  });
}

std::shared_ptr<Promise<DiarizationResult>> SpeakerDiarization::processFile(const std::string& path) {
  return Promise<DiarizationResult>::async([self = shared_cast<SpeakerDiarization>(), path]() {
    ProgressBridge bridge(self.get());
    const bool wantsProgress = self->getOnProgress().has_value();
    return toDiarizationResult(
        self->engine_.processFile(path, wantsProgress ? &bridge : nullptr));
  });
}

std::shared_ptr<Promise<void>> SpeakerDiarization::unload() {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<SpeakerDiarization>(), ticket]() {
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
