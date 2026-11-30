// ------------------------------------------------------------------------------
// SourceSeparationEngine.hpp
// Music source separation (vocals / accompaniment, or UVR stems) via sherpa-onnx.
// ------------------------------------------------------------------------------
#pragma once

#include "ModelSingleton.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct SherpaOnnxOfflineSourceSeparation;

namespace margelo::nitro::onnx::speech {

/** One separated stem (a mono or multi-channel track). */
struct SourceSeparationEngineStem {
  /** Flattened channel-major samples: channels[c] has `numSamples` values. */
  std::vector<std::vector<float>> channels;
  int32_t numSamples = 0;
};

/** Result of a separation run. */
struct SourceSeparationEngineResult {
  std::vector<SourceSeparationEngineStem> stems;
  int32_t sampleRate = 0;
  int32_t numChannels = 0;
};

/** Native configuration for the source separation engine. */
struct SourceSeparationEngineConfig {
  std::string modelDir;
  /** Spleeter vocals model file. */
  std::string spleeterVocals;
  /** Spleeter accompaniment model file. */
  std::string spleeterAccompaniment;
  /** UVR (MDX-Net) model file; an alternative to the Spleeter pair. */
  std::string uvrModel;
  int32_t numThreads = 1;
  bool debug = false;
  std::string provider = "cpu";

  std::string cacheSignature() const {
    return modelDir + "|sourcesep|" + spleeterVocals + "|" + spleeterAccompaniment + "|" + uvrModel +
           "|" + std::to_string(numThreads) + "|" + (debug ? "debug=1" : "debug=0") + "|" + provider;
  }
};

/** Source separation engine. */
class SourceSeparationEngine final {
 public:
  SourceSeparationEngine() = default;
  ~SourceSeparationEngine();

  SourceSeparationEngine(const SourceSeparationEngine&) = delete;
  SourceSeparationEngine& operator=(const SourceSeparationEngine&) = delete;

  void load(const SourceSeparationEngineConfig& config);
  bool isLoaded() const;
  /** Output sample rate of the model (44100 for both Spleeter and UVR). */
  int32_t outputSampleRate() const;
  /** Number of stems produced by the loaded model (2 for Spleeter 2-stems). */
  int32_t numStems() const;
  /**
   * Separate multi-channel audio. `channels[c]` must all have the same length.
   * Input may be at any sample rate; it is resampled internally.
   */
  SourceSeparationEngineResult separate(const std::vector<std::vector<float>>& channels,
                                        int32_t sampleRate);
  void unload();

 private:
  mutable std::mutex mutex_;
  SourceSeparationEngineConfig config_;
  std::shared_ptr<const SherpaOnnxOfflineSourceSeparation> engine_;
};

}  // namespace margelo::nitro::onnx::speech
