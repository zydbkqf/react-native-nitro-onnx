// ------------------------------------------------------------------------------
// ForcedAlignerEngine.cpp
// ------------------------------------------------------------------------------
#include "ForcedAlignerEngine.hpp"

#include "ModelPaths.hpp"

#include "AudioFileReader.hpp"
#include "sherpa-onnx/c-api/c-api.h"

#include <climits>
#include <cstdint>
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

ModelSingleton<const SherpaOnnxForcedAligner> gAlignerCache;

}  // namespace

ForcedAlignerEngine::~ForcedAlignerEngine() {
  unload();
}

void ForcedAlignerEngine::load(const ForcedAlignerEngineConfig& config) {
  std::lock_guard<std::mutex> lock(mutex_);
  requireNonEmpty(config.modelDir, "Forced aligner model directory");
  requireRegularFile(optionalModelPath(config.modelDir, config.lexicon), "Forced aligner lexicon");
  config_ = config;

  auto cached = gAlignerCache.getOrCreate(config_.cacheSignature(), [this](const std::string&) {
    SherpaOnnxForcedAlignerConfig c;
    std::memset(&c, 0, sizeof(c));

    // Keep the resolved path alive for the whole create call: config copies
    // the string internally, but the pointer must still be valid when
    // SherpaOnnxCreateForcedAligner() reads it.
    // `lexicon` is mandatory here (upstream throws "lexicon does not exist" if
    // it cannot stat it), so joinPath never receives an empty name - the empty
    // name would resolve to modelDir and fail that stat with a confusing path.
    const std::string lexiconPath = joinPath(config_.modelDir, config_.lexicon);

    c.model_dir = config_.modelDir.c_str();
    c.lexicon = lexiconPath.c_str();
    c.options.beam = config_.beam;
    c.options.retry_beam = config_.retryBeam;
    c.options.transition_scale = config_.transitionScale;
    c.options.self_loop_scale = config_.selfLoopScale;
    c.options.acoustic_scale = config_.acousticScale;
    c.debug = config_.debug ? 1 : 0;

    const SherpaOnnxForcedAligner* aligner = SherpaOnnxCreateForcedAligner(&c);
    if (aligner == nullptr) {
      throw std::runtime_error(
          "Failed to create forced aligner (model_dir=" + config_.modelDir +
          ", lexicon=" + joinPath(config_.modelDir, config_.lexicon) + ")");
    }
    return std::shared_ptr<const SherpaOnnxForcedAligner>(aligner,
                                                          SherpaOnnxDestroyForcedAligner);
  });

  aligner_ = cached;
}

bool ForcedAlignerEngine::isLoaded() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return aligner_ != nullptr;
}

int32_t ForcedAlignerEngine::getSampleRate() const {
  return kSampleRate;
}

ForcedAlignmentResultNative ForcedAlignerEngine::align(const std::vector<float>& samples,
                                                       const std::string& text) {
  std::shared_ptr<const SherpaOnnxForcedAligner> aligner;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    aligner = aligner_;
  }
  if (aligner == nullptr) {
    throw std::runtime_error("Forced aligner not loaded");
  }

  // Empty input is a user error (nothing to align), not a native failure.
  if (samples.empty() || text.empty()) {
    return {};
  }
  // sherpa takes the sample count as int32_t; anything longer would wrap negative.
  if (samples.size() > static_cast<size_t>(INT32_MAX)) {
    throw std::invalid_argument("Audio is too long for forced alignment (over INT32_MAX samples)");
  }

  const SherpaOnnxOfflineStream* stream = SherpaOnnxForcedAlignerCreateStream(aligner.get());
  if (stream == nullptr) {
    throw std::runtime_error("Failed to create forced alignment stream");
  }

  SherpaOnnxAcceptWaveformOffline(stream, kSampleRate, samples.data(),
                                  static_cast<int32_t>(samples.size()));

  const SherpaOnnxForcedAlignmentResult* raw =
      SherpaOnnxForcedAlignerCompute(aligner.get(), stream, text.c_str());
  if (raw == nullptr) {
    SherpaOnnxDestroyOfflineStream(stream);
    throw std::runtime_error("Forced alignment failed");
  }

  // Both handles own memory that the copy loop below can throw out of.
  std::unique_ptr<const SherpaOnnxForcedAlignmentResult,
                  decltype(&SherpaOnnxDestroyForcedAlignmentResult)>
      rawGuard(raw, SherpaOnnxDestroyForcedAlignmentResult);
  std::unique_ptr<const SherpaOnnxOfflineStream, decltype(&SherpaOnnxDestroyOfflineStream)>
      streamGuard(stream, SherpaOnnxDestroyOfflineStream);

  ForcedAlignmentResultNative result;
  result.duration = raw->duration;
  result.textgrid = raw->textgrid != nullptr ? raw->textgrid : "";
  result.tiers.reserve(static_cast<size_t>(raw->num_tiers));
  for (int32_t t = 0; t < raw->num_tiers; ++t) {
    const SherpaOnnxForcedAlignmentTier& tier = raw->tiers[t];
    ForcedAlignmentTierNative out;
    out.name = tier.name != nullptr ? tier.name : "";
    out.intervals.reserve(static_cast<size_t>(tier.num_intervals));
    for (int32_t i = 0; i < tier.num_intervals; ++i) {
      const SherpaOnnxForcedAlignmentInterval& iv = tier.intervals[i];
      ForcedAlignmentIntervalNative interval;
      interval.start = iv.start;
      interval.end = iv.end;
      interval.text = iv.text != nullptr ? iv.text : "";
      out.intervals.push_back(std::move(interval));
    }
    result.tiers.push_back(std::move(out));
  }

  return result;
}

ForcedAlignmentResultNative ForcedAlignerEngine::alignFile(const std::string& path, const std::string& text,
                                                           const ReadLimits& limits) {
  const std::vector<float> samples =
      isWavFile(path) ? readWavFile(path, limits) : readRawPcmFile(path, limits);
  return align(samples, text);
}

void ForcedAlignerEngine::unload() {
  std::lock_guard<std::mutex> lock(mutex_);
  aligner_.reset();
}

}  // namespace margelo::nitro::onnx::speech
