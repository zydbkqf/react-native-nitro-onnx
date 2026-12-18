// ------------------------------------------------------------------------------
// StreamingDiarizationEngine.cpp
// ------------------------------------------------------------------------------
#include "StreamingDiarizationEngine.hpp"

#include "ModelPaths.hpp"
#include "ResourceDir.hpp"
#include "sherpa-onnx/c-api/c-api.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace margelo::nitro::onnx::speech {

namespace {

constexpr int32_t kSampleRate = 16000;

std::string joinPath(const std::string& dir, const std::string& file) {
  if (file.empty()) {
    return dir;
  }
  if (file[0] == '/') {
    return file;
  }
  if (dir.empty()) {
    return file;
  }
  if (dir.back() == '/') {
    return dir + file;
  }
  return dir + "/" + file;
}

/**
 * Cosine similarity lives in [-1, 1]. A threshold above 1 can never be reached,
 * so every turn becomes its own speaker; a negative or zero threshold accepts
 * turns that are actually dissimilar (cosine 0 means orthogonal), which in
 * practice collapses the recording into one or two huge clusters. Restricting the
 * value to (0, 1] is therefore a product decision that keeps the clustering
 * meaningful, not a mathematical necessity. Negative durations and a zero thread
 * count would otherwise reach sherpa unvalidated and fail there with a far less
 * obvious message.
 */
void validateConfig(const StreamingDiarizationEngineConfig& c) {
  requireRegularFile(optionalModelPath(c.modelDir, c.embeddingModel), "Speaker embedding model");
  if (!(c.threshold > 0.0f && c.threshold <= 1.0f)) {
    throw std::invalid_argument("threshold must be a cosine similarity in (0, 1]");
  }
  if (!(c.minSilenceDuration >= 0.0f) || !std::isfinite(c.minSilenceDuration)) {
    throw std::invalid_argument("minSilenceDuration must be >= 0 seconds");
  }
  if (!(c.minSpeechDuration >= 0.0f) || !std::isfinite(c.minSpeechDuration)) {
    throw std::invalid_argument("minSpeechDuration must be >= 0 seconds");
  }
  if (!(c.minSegmentDuration >= 0.0f) || !std::isfinite(c.minSegmentDuration)) {
    throw std::invalid_argument("minSegmentDuration must be >= 0 seconds");
  }
  if (c.numThreads < 1) {
    throw std::invalid_argument("numThreads must be >= 1");
  }
}

std::vector<float> normalized(const std::vector<float>& v) {  double norm = 0.0;
  for (float x : v) {
    norm += static_cast<double>(x) * x;
  }
  norm = std::sqrt(norm);
  if (norm == 0.0) {
    return v;
  }
  std::vector<float> out(v.size());
  for (size_t i = 0; i < v.size(); ++i) {
    out[i] = static_cast<float>(v[i] / norm);
  }
  return out;
}

float cosine(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size() || a.empty()) {
    return -1.0f;
  }
  double dot = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
  }
  return static_cast<float>(dot);
}

}  // namespace

StreamingDiarizationEngine::~StreamingDiarizationEngine() {
  unload();
}

void StreamingDiarizationEngine::load(const StreamingDiarizationEngineConfig& config) {
  std::lock_guard<std::mutex> lock(mutex_);
  // Validate before tearing anything down: a rejected configuration must leave a
  // working instance intact instead of unloading the models and then throwing.
  validateConfig(config);
  unloadLocked();

  config_ = config;

  const std::string resDir = getResourceDir();
  const std::string vadModel = config_.vadModel.empty()
                                   ? (resDir.empty() ? "silero_vad.onnx" : resDir + "/silero_vad.onnx")
                                   : joinPath(config_.modelDir, config_.vadModel);

  SherpaOnnxVadModelConfig vadConfig;
  std::memset(&vadConfig, 0, sizeof(vadConfig));
  vadConfig.silero_vad.model = vadModel.c_str();
  vadConfig.silero_vad.threshold = 0.5f;
  vadConfig.silero_vad.min_silence_duration = config_.minSilenceDuration;
  vadConfig.silero_vad.min_speech_duration = config_.minSpeechDuration;
  vadConfig.silero_vad.window_size = 512;
  vadConfig.sample_rate = kSampleRate;
  vadConfig.num_threads = 1;
  vadConfig.debug = config_.debug ? 1 : 0;

  vad_ = SherpaOnnxCreateVoiceActivityDetector(&vadConfig, 30.0f);
  if (vad_ == nullptr) {
    throw std::runtime_error("Failed to create VAD for streaming diarization");
  }

  speakerEngine_ = std::make_unique<SpeakerEngine>();
  SpeakerEngineConfig speakerConfig;
  speakerConfig.modelDir = config_.modelDir;
  speakerConfig.model = config_.embeddingModel;
  speakerConfig.numThreads = config_.numThreads;
  speakerEngine_->load(speakerConfig);

  centroids_.clear();
  centroidCounts_.clear();
  loaded_ = true;
}

bool StreamingDiarizationEngine::isLoaded() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return loaded_;
}

int32_t StreamingDiarizationEngine::getSampleRate() const {
  return kSampleRate;
}

std::vector<StreamingDiarizationSegmentNative> StreamingDiarizationEngine::accept(
    const std::vector<float>& samples) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!loaded_) {
    throw std::runtime_error("Streaming diarization not loaded");
  }
  if (!samples.empty()) {
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(vad_, samples.data(),
                                                  static_cast<int32_t>(samples.size()));
  }
  return drainLocked();
}

std::vector<StreamingDiarizationSegmentNative> StreamingDiarizationEngine::flush() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!loaded_) {
    throw std::runtime_error("Streaming diarization not loaded");
  }
  // Flush turns the in-flight turn into a queued segment, including the
  // sub-window tail that would otherwise be dropped.
  SherpaOnnxVoiceActivityDetectorFlush(vad_);
  return drainLocked();
}

int32_t StreamingDiarizationEngine::speakerCount() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return static_cast<int32_t>(centroids_.size());
}

void StreamingDiarizationEngine::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (vad_ != nullptr) {
    SherpaOnnxVoiceActivityDetectorReset(vad_);
  }
  centroids_.clear();
  centroidCounts_.clear();
}

void StreamingDiarizationEngine::unload() {
  std::lock_guard<std::mutex> lock(mutex_);
  unloadLocked();
}

void StreamingDiarizationEngine::unloadLocked() {
  if (vad_ != nullptr) {
    SherpaOnnxDestroyVoiceActivityDetector(vad_);
    vad_ = nullptr;
  }
  speakerEngine_.reset();
  centroids_.clear();
  centroidCounts_.clear();
  loaded_ = false;
}

std::vector<StreamingDiarizationSegmentNative> StreamingDiarizationEngine::drainLocked() {
  std::vector<StreamingDiarizationSegmentNative> out;

  while (!SherpaOnnxVoiceActivityDetectorEmpty(vad_)) {
    const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(vad_);
    if (seg == nullptr) {
      break;
    }

    const int32_t n = seg->n;
    std::vector<float> samples(seg->samples, seg->samples + n);
    const float startMs = seg->start >= 0 ? static_cast<float>(seg->start) * 1000.0f / kSampleRate
                                          : 0.0f;
    const float endMs = startMs + static_cast<float>(n) * 1000.0f / kSampleRate;

    SherpaOnnxDestroySpeechSegment(seg);
    SherpaOnnxVoiceActivityDetectorPop(vad_);

    if (endMs - startMs < config_.minSegmentDuration * 1000.0f) {
      // Too short for a reliable embedding; dropping it keeps clusters clean.
      continue;
    }

    int32_t speaker = -1;
    try {
      speaker = assignSpeaker(speakerEngine_->computeEmbedding(samples));
    } catch (const std::exception&) {
      // A failed embedding (e.g. pure noise that the extractor rejects) must
      // not kill the stream; the turn is emitted with speaker -1 instead.
      speaker = -1;
    }

    StreamingDiarizationSegmentNative turn;
    turn.startMs = startMs;
    turn.endMs = endMs;
    turn.speaker = speaker;
    out.push_back(std::move(turn));
  }

  return out;
}

int32_t StreamingDiarizationEngine::assignSpeaker(const std::vector<float>& embedding) {
  if (embedding.empty()) {
    return -1;
  }
  const std::vector<float> emb = normalized(embedding);

  int32_t best = -1;
  float bestScore = -1.0f;
  for (size_t i = 0; i < centroids_.size(); ++i) {
    const float score = cosine(emb, centroids_[i]);
    if (score > bestScore) {
      bestScore = score;
      best = static_cast<int32_t>(i);
    }
  }

  if (best >= 0 && bestScore >= config_.threshold) {
    // Running mean, then re-normalize so the next cosine stays meaningful.
    const int32_t count = ++centroidCounts_[best];
    std::vector<float>& c = centroids_[best];
    for (size_t i = 0; i < c.size(); ++i) {
      c[i] = static_cast<float>((c[i] * (count - 1) + emb[i]) / count);
    }
    c = normalized(c);
    return best;
  }

  centroids_.push_back(emb);
  centroidCounts_.push_back(1);
  return static_cast<int32_t>(centroids_.size()) - 1;
}

}  // namespace margelo::nitro::onnx::speech
