// ------------------------------------------------------------------------------
// SpeechEnhancementEngine.cpp
// ------------------------------------------------------------------------------
#include "SpeechEnhancementEngine.hpp"

#include "ModelPaths.hpp"

#include "AudioFileReader.hpp"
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

void fillModelConfig(
    SherpaOnnxOfflineSpeechDenoiserModelConfig& m,
    const SpeechEnhancementEngineConfig& config,
    const std::string& modelPath,
    const std::string& enrollPath,
    const std::string& chunkPath,
    const std::string& voiceSamplePath) {
  std::memset(&m, 0, sizeof(m));
  m.num_threads = config.numThreads;
  m.debug = config.debug ? 1 : 0;
  m.provider = config.provider.c_str();
  switch (config.type) {
    case DenoiserEngineType::GTCRN:
      m.gtcrn.model = modelPath.c_str();
      break;
    case DenoiserEngineType::DPDFNET:
      m.dpdfnet.model = modelPath.c_str();
      m.dpdfnet.attenuation_limit_db = config.attenuationLimitDb;
      break;
    case DenoiserEngineType::VOXLOCK:
      m.voxlock.enroll_model = enrollPath.c_str();
      m.voxlock.chunk_model = chunkPath.c_str();
      // Exception to the general "empty string is not unset" rule: upstream
      // documents "" for this slot as "no enrollment file, take the loudest
      // 3 s of the input audio instead". So an empty std::string is passed
      // through as "" (not nullptr) - nullptr would lose that documented
      // meaning even though it happens to behave the same today.
      m.voxlock.voice_sample = voiceSamplePath.c_str();
      break;
  }
}

SpeechEnhancementEngineAudio fromDenoised(const SherpaOnnxDenoisedAudio* audio) {
  SpeechEnhancementEngineAudio result;
  if (audio != nullptr && audio->samples != nullptr && audio->n > 0) {
    result.samples.assign(audio->samples, audio->samples + audio->n);
    result.sampleRate = audio->sample_rate;
  }
  return result;
}

void requireFile(const std::string& path, const char* what) {
  // is_regular_file, not exists(): joinPath(dir, "") folds an empty optional
  // field back to the directory itself, and a directory would pass exists().
  if (path.empty() || !std::filesystem::is_regular_file(path)) {
    throw std::runtime_error(std::string(what) + " not found: " + path);
  }
}

ModelSingleton<const SherpaOnnxOfflineSpeechDenoiser> gOfflineDenoiserCache;
ModelSingleton<const SherpaOnnxOnlineSpeechDenoiser> gOnlineDenoiserCache;

}  // namespace

SpeechEnhancementEngine::~SpeechEnhancementEngine() {
  unload();
}

void SpeechEnhancementEngine::load(const SpeechEnhancementEngineConfig& config) {
  std::lock_guard<std::mutex> lock(mutex_);
  config_ = config;
  offline_.reset();
  online_.reset();
  // A new configuration starts without a leftover enrollment clip; use
  // config.voiceSamplePath or setVoiceSample() to enroll again.
  voiceSample_.clear();
  voiceSampleRate_ = 16000;

  // Fail fast on missing model files; actual denoiser construction is lazy so
  // pure-offline users never pay for the online model (and vice versa).
  if (config_.type == DenoiserEngineType::VOXLOCK) {
    requireFile(joinPath(config_.modelDir, config_.enrollModel), "VoxLock enroll model");
    requireFile(joinPath(config_.modelDir, config_.chunkModel), "VoxLock chunk model");
  } else {
    requireFile(joinPath(config_.modelDir, config_.model), "Speech enhancement model");
  }
  loaded_ = true;
}

void SpeechEnhancementEngine::ensureOfflineLocked() {
  if (offline_ != nullptr) {
    return;
  }
  const std::string modelPath = joinPath(config_.modelDir, config_.model);
  const std::string enrollPath = joinPath(config_.modelDir, config_.enrollModel);
  const std::string chunkPath = joinPath(config_.modelDir, config_.chunkModel);
  // Optional file: keep it empty when unset. joinPath(modelDir, "") returns
  // modelDir itself, and model.voice_sample would then point at a directory
  // that sherpa tries to open as a WAV (VoxLock can also enroll later via
  // setVoiceSample instead of a file).
  const std::string voiceSamplePath = optionalModelPath(config_.modelDir, config_.voiceSamplePath);

  auto create = [&]() {
    SherpaOnnxOfflineSpeechDenoiserConfig c;
    std::memset(&c, 0, sizeof(c));
    fillModelConfig(c.model, config_, modelPath, enrollPath, chunkPath, voiceSamplePath);
    const SherpaOnnxOfflineSpeechDenoiser* sd = SherpaOnnxCreateOfflineSpeechDenoiser(&c);
    if (sd == nullptr) {
      throw std::runtime_error("Failed to create offline speech denoiser");
    }
    return std::shared_ptr<const SherpaOnnxOfflineSpeechDenoiser>(
        sd, SherpaOnnxDestroyOfflineSpeechDenoiser);
  };

  if (config_.type == DenoiserEngineType::VOXLOCK) {
    // VoxLock holds per-speaker enrollment state, so it must not be shared
    // through the model cache: another engine enrolling a different speaker
    // would silently take over this one's denoiser.
    offline_ = create();
  } else {
    const std::string offlineKey = config_.cacheSignature() + "|offline";
    offline_ = gOfflineDenoiserCache.getOrCreate(offlineKey, [&](const std::string&) { return create(); });
  }

  if (!voiceSample_.empty()) {
    // Enrollment is the whole point of VoxLock: a rejected sample means the
    // denoiser would silently fall back to non-target-speaker mode, so surface
    // it instead of ignoring the return value.
    const int32_t rc = SherpaOnnxOfflineSpeechDenoiserSetVoiceSample(
        offline_.get(), voiceSample_.data(), static_cast<int32_t>(voiceSample_.size()),
        voiceSampleRate_);
    // The C API returns 0 on success and -1 on failure.
    if (rc != 0) {
      throw std::runtime_error(
          "VoxLock rejected the enrollment sample (expected >= 3 s of clean target-speaker audio)");
    }
  }
}

void SpeechEnhancementEngine::ensureOnlineLocked() {
  if (online_ != nullptr) {
    return;
  }
  const std::string modelPath = joinPath(config_.modelDir, config_.model);
  const std::string enrollPath = joinPath(config_.modelDir, config_.enrollModel);
  const std::string chunkPath = joinPath(config_.modelDir, config_.chunkModel);
  // Optional file: keep it empty when unset. joinPath(modelDir, "") returns
  // modelDir itself, and model.voice_sample would then point at a directory
  // that sherpa tries to open as a WAV (VoxLock can also enroll later via
  // setVoiceSample instead of a file).
  const std::string voiceSamplePath = optionalModelPath(config_.modelDir, config_.voiceSamplePath);

  auto create = [&]() {
    SherpaOnnxOnlineSpeechDenoiserConfig c;
    std::memset(&c, 0, sizeof(c));
    fillModelConfig(c.model, config_, modelPath, enrollPath, chunkPath, voiceSamplePath);
    const SherpaOnnxOnlineSpeechDenoiser* sd = SherpaOnnxCreateOnlineSpeechDenoiser(&c);
    if (sd == nullptr) {
      throw std::runtime_error("Failed to create online speech denoiser");
    }
    return std::shared_ptr<const SherpaOnnxOnlineSpeechDenoiser>(
        sd, SherpaOnnxDestroyOnlineSpeechDenoiser);
  };

  if (config_.type == DenoiserEngineType::VOXLOCK) {
    online_ = create();  // per-speaker state, see ensureOfflineLocked()
  } else {
    const std::string onlineKey = config_.cacheSignature() + "|online";
    online_ = gOnlineDenoiserCache.getOrCreate(onlineKey, [&](const std::string&) { return create(); });
  }

  if (!voiceSample_.empty()) {
    const int32_t rc = SherpaOnnxOnlineSpeechDenoiserSetVoiceSample(
        online_.get(), voiceSample_.data(), static_cast<int32_t>(voiceSample_.size()),
        voiceSampleRate_);
    // The C API returns 0 on success and -1 on failure.
    if (rc != 0) {
      throw std::runtime_error(
          "VoxLock rejected the enrollment sample (expected >= 3 s of clean target-speaker audio)");
    }
  }
}

bool SpeechEnhancementEngine::isLoaded() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return loaded_;
}

int32_t SpeechEnhancementEngine::getSampleRate() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!loaded_) {
    throw std::runtime_error("Speech enhancement not loaded");
  }
  if (offline_ != nullptr) {
    return SherpaOnnxOfflineSpeechDenoiserGetSampleRate(offline_.get());
  }
  if (online_ != nullptr) {
    return SherpaOnnxOnlineSpeechDenoiserGetSampleRate(online_.get());
  }
  // Neither denoiser has been instantiated yet. Do not build a model just to
  // read the sample rate: the module I/O contract is 16 kHz mono, and the
  // authoritative rate is returned on the first EnhancedAudio after
  // denoise() / processChunk() has actually created the engine.
  return 16000;
}

SpeechEnhancementEngineAudio SpeechEnhancementEngine::denoise(const std::vector<float>& samples) {
  std::shared_ptr<const SherpaOnnxOfflineSpeechDenoiser> offline;
  int32_t sampleRate = 16000;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!loaded_) {
      throw std::runtime_error("Speech enhancement not loaded");
    }
    ensureOfflineLocked();
    offline = offline_;
    sampleRate = SherpaOnnxOfflineSpeechDenoiserGetSampleRate(offline.get());
  }

  const SherpaOnnxDenoisedAudio* audio = SherpaOnnxOfflineSpeechDenoiserRun(
      offline.get(), samples.data(), static_cast<int32_t>(samples.size()), sampleRate);
  auto result = fromDenoised(audio);
  SherpaOnnxDestroyDenoisedAudio(audio);
  return result;
}

SpeechEnhancementEngineAudio SpeechEnhancementEngine::denoiseFile(const std::string& path,
                                                                  const ReadLimits& limits) {
  const std::vector<float> samples =
      isWavFile(path) ? readWavFile(path, limits) : readRawPcmFile(path, limits);
  return denoise(samples);
}

int32_t SpeechEnhancementEngine::getFrameShiftInSamples() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!loaded_) {
    throw std::runtime_error("Speech enhancement not loaded");
  }
  ensureOnlineLocked();
  return SherpaOnnxOnlineSpeechDenoiserGetFrameShiftInSamples(online_.get());
}

SpeechEnhancementEngineAudio SpeechEnhancementEngine::processChunk(const std::vector<float>& samples) {
  std::shared_ptr<const SherpaOnnxOnlineSpeechDenoiser> online;
  int32_t sampleRate = 16000;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!loaded_) {
      throw std::runtime_error("Speech enhancement not loaded");
    }
    ensureOnlineLocked();
    online = online_;
    sampleRate = SherpaOnnxOnlineSpeechDenoiserGetSampleRate(online.get());
  }

  const SherpaOnnxDenoisedAudio* audio = SherpaOnnxOnlineSpeechDenoiserRun(
      online.get(), samples.data(), static_cast<int32_t>(samples.size()), sampleRate);
  auto result = fromDenoised(audio);
  if (result.sampleRate == 16000 && result.samples.empty()) {
    result.sampleRate = sampleRate;
  }
  SherpaOnnxDestroyDenoisedAudio(audio);
  return result;
}

SpeechEnhancementEngineAudio SpeechEnhancementEngine::flush() {
  std::shared_ptr<const SherpaOnnxOnlineSpeechDenoiser> online;
  int32_t sampleRate = 16000;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!loaded_) {
      throw std::runtime_error("Speech enhancement not loaded");
    }
    ensureOnlineLocked();
    online = online_;
    sampleRate = SherpaOnnxOnlineSpeechDenoiserGetSampleRate(online.get());
  }

  const SherpaOnnxDenoisedAudio* audio = SherpaOnnxOnlineSpeechDenoiserFlush(online.get());
  auto result = fromDenoised(audio);
  if (result.sampleRate == 16000 && result.samples.empty()) {
    result.sampleRate = sampleRate;
  }
  SherpaOnnxDestroyDenoisedAudio(audio);
  return result;
}

void SpeechEnhancementEngine::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (online_ != nullptr) {
    SherpaOnnxOnlineSpeechDenoiserReset(online_.get());
  }
}

void SpeechEnhancementEngine::setVoiceSample(const std::vector<float>& samples,
                                             int32_t sampleRate) {
  if (samples.empty()) {
    throw std::invalid_argument("Voice sample is empty");
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (!loaded_) {
    throw std::runtime_error("Speech enhancement not loaded");
  }
  voiceSample_ = samples;
  voiceSampleRate_ = sampleRate > 0 ? sampleRate : 16000;

  if (offline_ != nullptr) {
    if (SherpaOnnxOfflineSpeechDenoiserSetVoiceSample(
            offline_.get(), voiceSample_.data(), static_cast<int32_t>(voiceSample_.size()),
            voiceSampleRate_) != 0) {
      throw std::runtime_error("Failed to set the VoxLock voice sample (offline)");
    }
  }
  if (online_ != nullptr) {
    // The online denoiser resets itself on success, so the new clip applies to
    // the next chunk instead of the rest of the current utterance.
    if (SherpaOnnxOnlineSpeechDenoiserSetVoiceSample(
            online_.get(), voiceSample_.data(), static_cast<int32_t>(voiceSample_.size()),
            voiceSampleRate_) != 0) {
      throw std::runtime_error("Failed to set the VoxLock voice sample (online)");
    }
  }
}

void SpeechEnhancementEngine::setVoiceSampleFromFile(const std::string& path,
                                                     const ReadLimits& limits) {
  setVoiceSample(readWavFile(path, limits), 16000);
}

void SpeechEnhancementEngine::unload() {
  std::lock_guard<std::mutex> lock(mutex_);
  online_.reset();
  offline_.reset();
  loaded_ = false;
}

}  // namespace margelo::nitro::onnx::speech
