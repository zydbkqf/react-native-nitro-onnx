// ------------------------------------------------------------------------------
// SourceSeparationEngine.cpp
// ------------------------------------------------------------------------------
#include "SourceSeparationEngine.hpp"

#include "ModelPaths.hpp"

#include "sherpa-onnx/c-api/c-api.h"

#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace margelo::nitro::onnx::speech {

namespace {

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

void requireFile(const std::string& path, const char* what) {
  // is_regular_file, not exists(): joinPath(dir, "") folds an empty optional
  // field back to the directory itself, and a directory would pass exists().
  if (path.empty() || !std::filesystem::is_regular_file(path)) {
    throw std::invalid_argument(std::string(what) + " not found: " + path);
  }
}

ModelSingleton<const SherpaOnnxOfflineSourceSeparation> gSourceSeparationCache;

}  // namespace

SourceSeparationEngine::~SourceSeparationEngine() {
  unload();
}

void SourceSeparationEngine::load(const SourceSeparationEngineConfig& config) {
  std::lock_guard<std::mutex> lock(mutex_);
  const bool hasSpleeter = !config.spleeterVocals.empty() || !config.spleeterAccompaniment.empty();
  const bool hasUvr = !config.uvrModel.empty();
  if (!hasSpleeter && !hasUvr) {
    throw std::invalid_argument(
        "Source separation needs a spleeter pair (spleeterVocals + spleeterAccompaniment) "
        "or a uvrModel");
  }
  if (hasSpleeter && hasUvr) {
    throw std::invalid_argument(
        "Configure either the spleeter pair or uvrModel, not both");
  }
  if (hasSpleeter && (config.spleeterVocals.empty() || config.spleeterAccompaniment.empty())) {
    throw std::invalid_argument(
        "Spleeter needs both spleeterVocals and spleeterAccompaniment");
  }

  // Optional slots: an empty file name must stay empty (joinPath(dir, "") would
  // yield the directory itself and look like a configured-but-missing model).
  const std::string vocalsPath = optionalModelPath(config.modelDir, config.spleeterVocals);
  const std::string accompanimentPath =
      optionalModelPath(config.modelDir, config.spleeterAccompaniment);
  const std::string uvrPath = optionalModelPath(config.modelDir, config.uvrModel);
  if (hasSpleeter) {
    requireFile(vocalsPath, "Spleeter vocals model");
    requireFile(accompanimentPath, "Spleeter accompaniment model");
  } else {
    requireFile(uvrPath, "UVR model");
  }

  const std::string key = config.cacheSignature();
  engine_ = gSourceSeparationCache.getOrCreate(key, [&](const std::string&) {
    SherpaOnnxOfflineSourceSeparationConfig c;
    std::memset(&c, 0, sizeof(c));
    // The engine decides which family to build from `if (!field.empty())`, and
    // an "" here is not "unset" but an empty path, so the unused family's slots
    // must be nullptr rather than empty C strings.
    c.model.spleeter.vocals = hasSpleeter ? cPathOrNull(vocalsPath) : nullptr;
    c.model.spleeter.accompaniment = hasSpleeter ? cPathOrNull(accompanimentPath) : nullptr;
    c.model.uvr.model = hasUvr ? cPathOrNull(uvrPath) : nullptr;
    c.model.num_threads = config.numThreads;
    c.model.debug = config.debug ? 1 : 0;
    c.model.provider = config.provider.c_str();
    const SherpaOnnxOfflineSourceSeparation* ss = SherpaOnnxCreateOfflineSourceSeparation(&c);
    if (ss == nullptr) {
      throw std::runtime_error("Failed to create the source separation engine");
    }
    return std::shared_ptr<const SherpaOnnxOfflineSourceSeparation>(
        ss, SherpaOnnxDestroyOfflineSourceSeparation);
  });
}

bool SourceSeparationEngine::isLoaded() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return engine_ != nullptr;
}

int32_t SourceSeparationEngine::outputSampleRate() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (engine_ == nullptr) {
    throw std::runtime_error("Source separation not loaded");
  }
  return SherpaOnnxOfflineSourceSeparationGetOutputSampleRate(engine_.get());
}

int32_t SourceSeparationEngine::numStems() const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (engine_ == nullptr) {
    throw std::runtime_error("Source separation not loaded");
  }
  return SherpaOnnxOfflineSourceSeparationGetNumberOfStems(engine_.get());
}

SourceSeparationEngineResult SourceSeparationEngine::separate(
    const std::vector<std::vector<float>>& channels, int32_t sampleRate) {
  std::shared_ptr<const SherpaOnnxOfflineSourceSeparation> engine;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    engine = engine_;
  }
  if (engine == nullptr) {
    throw std::runtime_error("Source separation not loaded");
  }
  if (channels.empty()) {
    throw std::invalid_argument("Source separation needs at least one channel");
  }
  if (sampleRate <= 0) {
    throw std::invalid_argument("Source separation needs a positive sampleRate");
  }
  const size_t n = channels[0].size();
  if (n == 0) {
    throw std::invalid_argument("Source separation needs a non-empty buffer");
  }
  for (size_t i = 1; i < channels.size(); ++i) {
    if (channels[i].size() != n) {
      throw std::invalid_argument(
          "All source separation input channels must have the same length");
    }
  }

  std::vector<const float*> ptrs;
  ptrs.reserve(channels.size());
  for (const auto& ch : channels) {
    ptrs.push_back(ch.data());
  }

  const SherpaOnnxSourceSeparationOutput* out = SherpaOnnxOfflineSourceSeparationProcess(
      engine.get(), ptrs.data(), static_cast<int32_t>(channels.size()),
      static_cast<int32_t>(n), sampleRate);
  if (out == nullptr) {
    throw std::runtime_error("Source separation failed");
  }

  // Guard the C result: copying the stems below allocates, and a throw there
  // would otherwise skip the Destroy call.
  std::unique_ptr<const SherpaOnnxSourceSeparationOutput,
                  decltype(&SherpaOnnxDestroySourceSeparationOutput)>
      outGuard(out, SherpaOnnxDestroySourceSeparationOutput);

  SourceSeparationEngineResult result;
  result.sampleRate = out->sample_rate;
  result.numChannels = static_cast<int32_t>(channels.size());
  result.stems.reserve(static_cast<size_t>(out->num_stems));
  for (int32_t s = 0; s < out->num_stems; ++s) {
    const auto& stem = out->stems[s];
    SourceSeparationEngineStem nativeStem;
    nativeStem.numSamples = stem.n;
    nativeStem.channels.reserve(static_cast<size_t>(stem.num_channels));
    for (int32_t c = 0; c < stem.num_channels; ++c) {
      nativeStem.channels.emplace_back(stem.samples[c], stem.samples[c] + stem.n);
    }
    result.stems.push_back(std::move(nativeStem));
  }
  return result;
}

void SourceSeparationEngine::unload() {
  std::lock_guard<std::mutex> lock(mutex_);
  engine_.reset();
}

}  // namespace margelo::nitro::onnx::speech
