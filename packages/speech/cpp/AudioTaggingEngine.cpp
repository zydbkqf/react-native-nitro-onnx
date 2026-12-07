// ------------------------------------------------------------------------------
// AudioTaggingEngine.cpp
// ------------------------------------------------------------------------------
#include "AudioTaggingEngine.hpp"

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

void requireFile(const std::string& path, const char* what) {
  // is_regular_file, not exists(): joinPath(dir, "") folds an empty optional
  // field back to the directory itself, and a directory would pass exists().
  if (path.empty() || !std::filesystem::is_regular_file(path)) {
    throw std::invalid_argument(std::string(what) + " not found: " + path);
  }
}

ModelSingleton<const SherpaOnnxAudioTagging> gAudioTaggingCache;

}  // namespace

AudioTaggingEngine::~AudioTaggingEngine() {
  unload();
}

void AudioTaggingEngine::load(const AudioTaggingEngineConfig& config) {
  std::lock_guard<std::mutex> lock(mutex_);
  const bool hasZipformer = !config.zipformerModel.empty();
  const bool hasCed = !config.cedModel.empty();
  // Upstream picks a family from whichever field is non-empty, and when both are
  // set the choice is an implementation detail; the spec says exactly one.
  if (hasZipformer == hasCed) {
    throw std::invalid_argument(
        "Configure exactly one audio tagging model: zipformerModel or cedModel");
  }
  if (config.labelsPath.empty()) {
    throw std::invalid_argument("Audio tagging needs labelsPath (class_labels_indices.csv)");
  }
  // Optional slots go through optionalModelPath() so an unset file name stays
  // empty instead of collapsing to modelDir (joinPath(dir, "") == dir, which the
  // tagger's validator would then report as a missing model file).
  const std::string zipformerPath = optionalModelPath(config.modelDir, config.zipformerModel);
  const std::string cedPath = optionalModelPath(config.modelDir, config.cedModel);
  const std::string labelsPath = optionalModelPath(config.modelDir, config.labelsPath);
  if (!config.zipformerModel.empty()) {
    requireFile(zipformerPath, "Audio tagging zipformer model");
  } else {
    requireFile(cedPath, "Audio tagging CED model");
  }
  requireFile(labelsPath, "Audio tagging labels file");

  const std::string key = config.cacheSignature();
  tagger_ = gAudioTaggingCache.getOrCreate(key, [&](const std::string&) {
    SherpaOnnxAudioTaggingConfig c;
    std::memset(&c, 0, sizeof(c));
    c.model.zipformer.model = cPathOrNull(zipformerPath);
    // The tagger keys its model family off non-null/non-empty fields; both slots
    // are therefore nullable here even though exactly one is always filled.
    // Empty string means "use the zipformer model", so only pass a real path.
    // "" would be read as a real path by the validator, so "unset" must be nullptr.
    c.model.ced = cPathOrNull(cedPath);
    c.model.num_threads = config.numThreads;
    c.model.debug = config.debug ? 1 : 0;
    c.model.provider = config.provider.c_str();
    c.labels = labelsPath.c_str();
    c.top_k = config.topK;
    const SherpaOnnxAudioTagging* t = SherpaOnnxCreateAudioTagging(&c);
    if (t == nullptr) {
      throw std::runtime_error("Failed to create the audio tagger");
    }
    return std::shared_ptr<const SherpaOnnxAudioTagging>(t, SherpaOnnxDestroyAudioTagging);
  });
}

bool AudioTaggingEngine::isLoaded() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return tagger_ != nullptr;
}

std::vector<AudioTaggingEngineEvent> AudioTaggingEngine::tag(
    const std::vector<float>& samples, int32_t topK) {
  std::shared_ptr<const SherpaOnnxAudioTagging> tagger;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    tagger = tagger_;
  }
  if (tagger == nullptr) {
    throw std::runtime_error("Audio tagging not loaded");
  }
  if (samples.empty()) {
    throw std::invalid_argument("Audio tagging needs a non-empty buffer");
  }

  const SherpaOnnxOfflineStream* stream = SherpaOnnxAudioTaggingCreateOfflineStream(tagger.get());
  if (stream == nullptr) {
    throw std::runtime_error("Failed to create the audio tagging stream");
  }
  std::unique_ptr<const SherpaOnnxOfflineStream, decltype(&SherpaOnnxDestroyOfflineStream)>
      streamGuard(stream, SherpaOnnxDestroyOfflineStream);
  SherpaOnnxAcceptWaveformOffline(stream, 16000, samples.data(),
                                  static_cast<int32_t>(samples.size()));

  // Pass topK through untouched: sherpa reads a negative k as "use the config
  // default" and clamps a large k to the class count. The wrapper has already
  // turned an explicit -1 into INT32_MAX (= all labels), so the only negative
  // that reaches here is -1-with-no-value, i.e. exactly the documented
  // "omitted -> configured default" case.
  const SherpaOnnxAudioEvent* const* raw =
      SherpaOnnxAudioTaggingCompute(tagger.get(), stream, topK);

  // Free the C array even if copying an event throws (allocation failure).
  // unique_ptr does not fit here: the handle is `const T* const*`, i.e. the
  // pointer itself is const-qualified, which unique_ptr cannot store.
  struct ResultsGuard {
    const SherpaOnnxAudioEvent* const* p;
    ~ResultsGuard() {
      if (p != nullptr) {
        SherpaOnnxAudioTaggingFreeResults(p);
      }
    }
  } rawGuard{raw};

  std::vector<AudioTaggingEngineEvent> events;
  if (raw != nullptr) {
    for (int32_t i = 0; raw[i] != nullptr; ++i) {
      AudioTaggingEngineEvent e;
      e.name = raw[i]->name != nullptr ? raw[i]->name : "";
      e.index = raw[i]->index;
      e.prob = raw[i]->prob;
      events.push_back(std::move(e));
    }
  }
  return events;
}

std::vector<AudioTaggingEngineEvent> AudioTaggingEngine::tagFile(const std::string& path,
                                                                 int32_t topK,
                                                                 const ReadLimits& limits) {
  return tag(readWavFile(path, limits), topK);
}

void AudioTaggingEngine::unload() {
  std::lock_guard<std::mutex> lock(mutex_);
  tagger_.reset();
}

}  // namespace margelo::nitro::onnx::speech
