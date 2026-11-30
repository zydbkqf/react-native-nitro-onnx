// ------------------------------------------------------------------------------
// StreamingDiarizationEngine.hpp
// Streaming ("online") speaker diarization.
//
// sherpa-onnx only ships an offline diarization pipeline (pyannote
// segmentation + embedding + clustering over a whole recording). This engine
// builds a streaming equivalent on top of the pieces that are available:
//   VAD finds the speaker turns as audio arrives, every finished turn gets a
//   speaker embedding, and the embedding is assigned to an existing speaker or
//   starts a new one (incremental centroid clustering).
//
// Consequences worth knowing: turns are cut by VAD rather than by the pyannote
// segmentation model, and speakers are labelled greedily as they appear (a
// speaker who shows up late can still get a new id). Offline
// SpeakerDiarization remains the accurate path for a finished recording.
// ------------------------------------------------------------------------------
#pragma once

#include "AudioUtils.hpp"
#include "ForcedAlignerEngine.hpp"
#include "SpeakerEngine.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct SherpaOnnxVoiceActivityDetector;

namespace margelo::nitro::onnx::speech {

/** Native configuration for streaming diarization. */
struct StreamingDiarizationEngineConfig {
  /** Directory holding the embedding model (and the VAD model when given). */
  std::string modelDir;
  /** Speaker embedding model file name (e.g. campplus.onnx). */
  std::string embeddingModel;
  /** Optional custom Silero VAD model; empty uses the bundled one. */
  std::string vadModel;
  /** Cosine similarity above which a turn joins an existing speaker. */
  float threshold = 0.7f;
  float minSilenceDuration = 0.5f;
  float minSpeechDuration = 0.25f;
  /** Turns shorter than this are ignored instead of creating a speaker. */
  float minSegmentDuration = 0.3f;
  int32_t numThreads = 1;
  bool debug = false;
};

/** One finalized speaker turn. */
struct StreamingDiarizationSegmentNative {
  float startMs = 0.0f;
  float endMs = 0.0f;
  int32_t speaker = 0;
};

/** Streaming speaker diarization engine. */
class StreamingDiarizationEngine final {
 public:
  StreamingDiarizationEngine() = default;
  ~StreamingDiarizationEngine();

  StreamingDiarizationEngine(const StreamingDiarizationEngine&) = delete;
  StreamingDiarizationEngine& operator=(const StreamingDiarizationEngine&) = delete;

  void load(const StreamingDiarizationEngineConfig& config);
  bool isLoaded() const;
  int32_t getSampleRate() const;

  /** Feed 16 kHz mono f32 PCM; returns the turns completed by this call. */
  std::vector<StreamingDiarizationSegmentNative> accept(const std::vector<float>& samples);

  /** Flush the VAD tail so the last turn is emitted too. */
  std::vector<StreamingDiarizationSegmentNative> flush();

  /** Number of speakers discovered so far. */
  int32_t speakerCount() const;

  /** Drop all audio state and speakers, keeping the loaded models. */
  void reset();

  /** Thread-safe teardown: takes mutex_ itself. Safe to call while accept/flush run. */
  void unload();

 private:
  /**
   * Teardown body. Requires mutex_ to be held by the caller (load() already does,
   * and std::mutex is not recursive, so load() must not call the locked unload()).
   */
  void unloadLocked();

  std::vector<StreamingDiarizationSegmentNative> drainLocked();
  int32_t assignSpeaker(const std::vector<float>& embedding);

  mutable std::mutex mutex_;
  StreamingDiarizationEngineConfig config_;
  const SherpaOnnxVoiceActivityDetector* vad_ = nullptr;
  std::unique_ptr<SpeakerEngine> speakerEngine_;
  bool loaded_ = false;

  // Incremental clustering state.
  std::vector<std::vector<float>> centroids_;
  std::vector<int32_t> centroidCounts_;
};

}  // namespace margelo::nitro::onnx::speech
