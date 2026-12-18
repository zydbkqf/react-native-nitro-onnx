// ------------------------------------------------------------------------------
// AsrEngine.hpp
// Offline and streaming ASR wrappers backed by sherpa-onnx.
// Supports Whisper, Transducer, Paraformer, Zipformer, Conformer, Wenet,
// Telespeech, Moonshine, Dolphin, NeMo and SenseVoice through a unified
// AsrModelConfig structure.
// ------------------------------------------------------------------------------
#pragma once

#include "AudioUtils.hpp"
#include "AudioFileReader.hpp"
#include "ModelSingleton.hpp"

#include "AsrModelType.hpp"
#include "QnnArtifact.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

struct SherpaOnnxOfflineRecognizer;
struct SherpaOnnxOnlineRecognizer;
struct SherpaOnnxOfflineStream;
struct SherpaOnnxOnlineStream;

namespace margelo::nitro::onnx::speech {

/** Unified native configuration for any supported ASR model. */
struct AsrEngineConfig {
  AsrModelType type = AsrModelType::WHISPER;
  std::string modelDir;
  std::string tokensPath;
  std::string whisperEncoder;
  std::string whisperDecoder;
  std::string encoder;
  std::string decoder;
  std::string joiner;
  std::string model;
  std::string config;
  int32_t numThreads = 4;
  std::string decodingMethod = "greedy_search";
  int32_t maxActivePaths = 4;
  std::string language = "en";
  bool useItn = true;
  std::string hotwordsFile;
  std::string hotwordsBuf;
  float hotwordsScore = 1.5f;
  /** Comma-separated ITN rule FST paths (resolved against modelDir). */
  std::string ruleFsts;
  /** Comma-separated ITN FAR archive paths (resolved against modelDir). */
  std::string ruleFars;
  bool debug = false;
  // Accelerator providers are opt-in: "qnn" (Android, built with -DQNN_ROOT),
  // "nnapi" (Android, built with the NNAPI variant), "coreml" (Apple). The
  // default stays "cpu": the accelerators are either unavailable on the device
  // or slower than CPU for this workload, so measure before enabling one.
  std::string provider = "cpu";

  /**
   * QNN settings, used only when provider is "qnn".
   *
   * Empty values fall back to the libraries bundled in the app, addressed by
   * soname ("libQnnHtp.so" / "libQnnSystem.so"), which the dynamic loader
   * resolves from the native library dir. Set them explicitly to point at a
   * different runtime, e.g. one staged outside the APK.
   */
  std::string qnnBackendLib;
  /**
   * QNN context binaries are not configured separately: when `provider` is "qnn"
   * and encoder/decoder/joiner all end in ".bin", they are joined with commas and
   * passed as the context binary list (sherpa maps them positionally). A single
   * ".bin" model follows the same convention for single-model configs. ".onnx"
   * stays on the ORT QNN EP route; ".so" model libraries leave the context list
   * empty. Mixed extensions are rejected.
   */
  std::string qnnSystemLib;

  /** Cache-key signature covering options that change recognizer identity. */
  std::string cacheSignature() const;
};

/**
 * Model-file slots the QNN router inspects to classify native artifact vs ORT EP
 * candidate. Streaming transducer/zipformer/conformer are assembled from
 * encoder/decoder/joiner; offline zipformer-ctc and the single-model families use
 * the `model` slot, and Moonshine adds its encoder/decoder/joiner next to the
 * preprocessor. Empty slots are omitted.
 */
inline std::vector<std::string> qnnArtifactSlots(const AsrEngineConfig& config, bool streaming) {
  std::vector<std::string> slots;
  const auto push = [&](const std::string& file) {
    if (!file.empty()) {
      slots.push_back(file);
    }
  };
  switch (config.type) {
    case AsrModelType::WHISPER:
      push(config.whisperEncoder);
      push(config.whisperDecoder);
      break;
    case AsrModelType::TRANSDUCER:
    case AsrModelType::CONFORMER:
      push(config.encoder);
      push(config.decoder);
      push(config.joiner);
      break;
    case AsrModelType::ZIPFORMER:
      // Streaming zipformer is a transducer assembled from encoder/decoder/joiner;
      // offline zipformer-ctc carries the single `model` slot.
      if (streaming) {
        push(config.encoder);
        push(config.decoder);
        push(config.joiner);
      } else {
        push(config.model);
      }
      break;
    case AsrModelType::MOONSHINE:
      push(config.model);
      push(config.encoder);
      push(config.decoder);
      push(config.joiner);
      break;
    default:
      push(config.model);
      break;
  }
  return slots;
}

/** Native recognition result before conversion to the generated AsrResult. */
struct AsrEngineResult {
  std::string text;
  float score = 0.0f;
  float startMs = 0.0f;
  float endMs = 0.0f;
  std::vector<float> timestamps;
  std::string json;
};

/** Streaming ASR event listener. */
class StreamingAsrListener {
 public:
  virtual ~StreamingAsrListener() = default;
  virtual void onPartialResult(const AsrEngineResult& result) = 0;
  virtual void onFinalResult(const AsrEngineResult& result) = 0;
  virtual void onError(const std::string& error) = 0;
};

/** Offline ASR engine. */
class OfflineAsrEngine final {
 public:
  OfflineAsrEngine() = default;
  ~OfflineAsrEngine();

  OfflineAsrEngine(const OfflineAsrEngine&) = delete;
  OfflineAsrEngine& operator=(const OfflineAsrEngine&) = delete;

  void load(const AsrEngineConfig& config);
  bool isLoaded() const;
  AsrEngineResult recognize(const std::vector<float>& samples);
  /** Recognize with per-utterance hotwords via CreateOfflineStreamWithHotwords. */
  AsrEngineResult recognizeWithHotwords(const std::vector<float>& samples, const std::string& hotwords);
  /**
   * Decode several complete utterances in one call
   * (SherpaOnnxDecodeMultipleOfflineStreams), which lets sherpa batch the
   * encoder/decoder runs instead of paying the per-call overhead N times.
   * Results come back in input order.
   */
  std::vector<AsrEngineResult> recognizeBatch(const std::vector<std::vector<float>>& samples,
                                             const std::string& hotwords = std::string());
  AsrEngineResult recognizeFile(const std::string& path, const ReadLimits& limits = ReadLimits{});
  void unload();

 private:
  mutable std::mutex mutex_;
  AsrEngineConfig config_;
  std::shared_ptr<const SherpaOnnxOfflineRecognizer> recognizer_;
};

/** Streaming ASR engine. */
class StreamingAsrEngine final {
 public:
  StreamingAsrEngine() = default;
  ~StreamingAsrEngine();

  StreamingAsrEngine(const StreamingAsrEngine&) = delete;
  StreamingAsrEngine& operator=(const StreamingAsrEngine&) = delete;

  void load(const AsrEngineConfig& config, std::shared_ptr<StreamingAsrListener> listener);
  bool isLoaded() const;
  void acceptWaveform(const std::vector<float>& samples);
  AsrEngineResult finalize();
  /**
   * Replace per-stream hotwords and recreate the decoding stream via
   * CreateOnlineStreamWithHotwords. Pass an empty string to clear them.
   */
  void setHotwords(const std::string& hotwords);
  void reset();
  void unload();

 private:
  void createStreamLocked(const std::string& hotwords);

  mutable std::mutex mutex_;
  AsrEngineConfig config_;
  std::weak_ptr<StreamingAsrListener> listener_;
  std::shared_ptr<const SherpaOnnxOnlineRecognizer> recognizer_;
  std::shared_ptr<const SherpaOnnxOnlineStream> stream_;
  std::string streamHotwords_;
};

}  // namespace margelo::nitro::onnx::speech
