// ------------------------------------------------------------------------------
// ForcedAlignerEngine.hpp
// Word-level forced alignment backed by sherpa-onnx GMM (MFA) models.
//
// The model bundle must contain meta.json, final.alimdl (alignment model),
// tree and, when the feature chain is splice+LDA, lda.mat. A pronunciation
// lexicon is session data, not part of the model, so it is passed separately.
// ------------------------------------------------------------------------------
#pragma once

#include "AudioUtils.hpp"
#include "AudioFileReader.hpp"
#include "ModelSingleton.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct SherpaOnnxForcedAligner;

namespace margelo::nitro::onnx::speech {

/** Native configuration for the forced aligner. */
struct ForcedAlignerEngineConfig {
  std::string modelDir;
  std::string lexicon;
  // 0 keeps the sherpa-onnx defaults (10 / 40 / 1 / 0.1 / 0.1).
  float beam = 0.0f;
  float retryBeam = 0.0f;
  float transitionScale = 0.0f;
  float selfLoopScale = 0.0f;
  float acousticScale = 0.0f;
  bool debug = false;

  std::string cacheSignature() const {
    return modelDir + "|fa|" + lexicon + "|" + std::to_string(beam) + "|" +
           std::to_string(retryBeam) + "|" + std::to_string(transitionScale) + "|" +
           std::to_string(selfLoopScale) + "|" + std::to_string(acousticScale) + "|" +
           (debug ? "debug" : "nodebug");
  }
};

/** One aligned interval (a word, or a phone in the phones tier). */
struct ForcedAlignmentIntervalNative {
  float start = 0.0f;
  float end = 0.0f;
  std::string text;
};

/** One tier of the alignment: "phones" or "words". */
struct ForcedAlignmentTierNative {
  std::string name;
  std::vector<ForcedAlignmentIntervalNative> intervals;
};

/** Native alignment result. */
struct ForcedAlignmentResultNative {
  float duration = 0.0f;
  std::string textgrid;
  std::vector<ForcedAlignmentTierNative> tiers;
};

/** Forced alignment engine. */
class ForcedAlignerEngine final {
 public:
  ForcedAlignerEngine() = default;
  ~ForcedAlignerEngine();

  ForcedAlignerEngine(const ForcedAlignerEngine&) = delete;
  ForcedAlignerEngine& operator=(const ForcedAlignerEngine&) = delete;

  void load(const ForcedAlignerEngineConfig& config);
  bool isLoaded() const;

  /** Input sample rate expected by the alignment models (always 16 kHz). */
  int32_t getSampleRate() const;

  /** Align 16 kHz mono f32 PCM against the given transcript. */
  ForcedAlignmentResultNative align(const std::vector<float>& samples, const std::string& text);

  /** Align a WAV / raw PCM file against the given transcript. */
  ForcedAlignmentResultNative alignFile(const std::string& path, const std::string& text,
                                        const ReadLimits& limits = ReadLimits{});

  void unload();

 private:
  mutable std::mutex mutex_;
  ForcedAlignerEngineConfig config_;
  std::shared_ptr<const SherpaOnnxForcedAligner> aligner_;
};

}  // namespace margelo::nitro::onnx::speech
