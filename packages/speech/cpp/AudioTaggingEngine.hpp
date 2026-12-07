// ------------------------------------------------------------------------------
// AudioTaggingEngine.hpp
// Environmental audio tagging (AudioSet classes) backed by sherpa-onnx.
// Supports the zipformer tagger and the CED tagger.
// ------------------------------------------------------------------------------
#pragma once

#include "ModelSingleton.hpp"
#include "AudioFileReader.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct SherpaOnnxAudioTagging;

namespace margelo::nitro::onnx::speech {

/** One predicted AudioSet class. */
struct AudioTaggingEngineEvent {
  std::string name;
  int32_t index = -1;
  float prob = 0.0f;
};

/** Native configuration for the audio tagging engine. */
struct AudioTaggingEngineConfig {
  std::string modelDir;
  /** Zipformer model file (`model.onnx` / `model.int8.onnx`). */
  std::string zipformerModel;
  /** CED model file; mutually exclusive with `zipformerModel`. */
  std::string cedModel;
  /** class_labels_indices.csv shipped with the model. */
  std::string labelsPath;
  /** Default number of labels per call; -1 means all labels. */
  int32_t topK = 5;
  int32_t numThreads = 1;
  bool debug = false;
  std::string provider = "cpu";

  std::string cacheSignature() const {
    return modelDir + "|audiotagging|" + zipformerModel + "|" + cedModel + "|" + labelsPath +
           "|" + std::to_string(topK) + "|" + std::to_string(numThreads) + "|" +
           (debug ? "debug=1" : "debug=0") + "|" + provider;
  }
};

/** Audio tagging engine. */
class AudioTaggingEngine final {
 public:
  AudioTaggingEngine() = default;
  ~AudioTaggingEngine();

  AudioTaggingEngine(const AudioTaggingEngine&) = delete;
  AudioTaggingEngine& operator=(const AudioTaggingEngine&) = delete;

  void load(const AudioTaggingEngineConfig& config);
  bool isLoaded() const;
  /**
   * Tag a complete buffer of 16 kHz mono f32 PCM. `topK < 0` means "use the
   * configured default"; `topK >= 1` caps the list (sherpa clamps it to the
   * class count). The wrapper maps an explicit -1 to INT32_MAX, which sherpa
   * clamps to every label. Results are
   * ordered by descending probability.
   */
  std::vector<AudioTaggingEngineEvent> tag(const std::vector<float>& samples, int32_t topK);
  std::vector<AudioTaggingEngineEvent> tagFile(const std::string& path, int32_t topK,
                                              const ReadLimits& limits = ReadLimits{});
  void unload();

 private:
  mutable std::mutex mutex_;
  AudioTaggingEngineConfig config_;
  std::shared_ptr<const SherpaOnnxAudioTagging> tagger_;
};

}  // namespace margelo::nitro::onnx::speech
