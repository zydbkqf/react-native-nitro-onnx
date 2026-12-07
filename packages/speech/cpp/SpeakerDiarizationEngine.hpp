// ------------------------------------------------------------------------------
// SpeakerDiarizationEngine.hpp
// Offline speaker diarization backed by sherpa-onnx.
// ------------------------------------------------------------------------------
#pragma once

#include "AudioUtils.hpp"
#include "AudioFileReader.hpp"
#include "ModelSingleton.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct SherpaOnnxOfflineSpeakerDiarization;

namespace margelo::nitro::onnx::speech {

/** Native configuration for the offline speaker diarization pipeline. */
struct SpeakerDiarizationEngineConfig {
  std::string modelDir;
  std::string segmentationModel;
  std::string embeddingModel;
  int32_t numClusters = 0;
  float threshold = 0.5f;
  float minDurationOn = 0.3f;
  float minDurationOff = 0.5f;
  bool computeConfidence = true;
  int32_t numThreads = 1;
  bool debug = false;
  std::string provider = "cpu";

  std::string cacheSignature() const {
    return modelDir + "|diarization|" + segmentationModel + "|" + embeddingModel + "|" +
           std::to_string(numClusters) + "|" + std::to_string(threshold) + "|" +
           std::to_string(minDurationOn) + "|" + std::to_string(minDurationOff) + "|" +
           (computeConfidence ? "conf" : "noconf") + "|" +
           std::to_string(numThreads) + "|" + provider + "|" + (debug ? "debug=1" : "debug=0");
  }
};

/** Native diarization segment (times in milliseconds). */
struct SpeakerDiarizationEngineSegment {
  float startMs = 0.0f;
  float endMs = 0.0f;
  int32_t speaker = 0;
  // [-1, 1] when computed; -2 marks "unavailable" exactly as the C API does.
  float confidence = -2.0f;
};

/**
 * Progress sink for offline diarization. Called once per embedded chunk with
 * the number of chunks already processed and the total chunk count.
 *
 * sherpa-onnx discards the C callback's return value, so the run cannot be
 * cancelled from here - this is a notification only. Throwing from
 * `onProgress` is caught at the C ABI boundary and re-raised once the run
 * finishes, so the result is discarded but nothing escapes into the library.
 */
class DiarizationProgressListener {
 public:
  virtual ~DiarizationProgressListener() = default;
  virtual void onProgress(int32_t processedChunks, int32_t totalChunks) = 0;
};

/** Native diarization result. */
struct SpeakerDiarizationEngineResult {
  int32_t numSpeakers = 0;
  std::vector<SpeakerDiarizationEngineSegment> segments;
};

/** Offline speaker diarization engine. */
class SpeakerDiarizationEngine final {
 public:
  SpeakerDiarizationEngine() = default;
  ~SpeakerDiarizationEngine();

  SpeakerDiarizationEngine(const SpeakerDiarizationEngine&) = delete;
  SpeakerDiarizationEngine& operator=(const SpeakerDiarizationEngine&) = delete;

  void load(const SpeakerDiarizationEngineConfig& config);
  bool isLoaded() const;
  int32_t getSampleRate() const;
  /** Pass `listener` (nullable) to observe chunk-level progress. */
  SpeakerDiarizationEngineResult process(const std::vector<float>& samples,
                                         DiarizationProgressListener* listener = nullptr);
  SpeakerDiarizationEngineResult processFile(const std::string& path,
                                             const ReadLimits& limits = ReadLimits{},
                                             DiarizationProgressListener* listener = nullptr);
  void unload();

 private:
  mutable std::mutex mutex_;
  SpeakerDiarizationEngineConfig config_;
  std::shared_ptr<const SherpaOnnxOfflineSpeakerDiarization> diarization_;
};

}  // namespace margelo::nitro::onnx::speech
