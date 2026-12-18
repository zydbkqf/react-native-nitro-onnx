// ------------------------------------------------------------------------------
// AsrEngine.cpp
// ------------------------------------------------------------------------------
#include "AsrEngine.hpp"

#include "ModelPaths.hpp"

#include "AudioFileReader.hpp"
#include "ProviderSupport.hpp"
#include "SherpaCreateGuard.hpp"
#include "sherpa-onnx/c-api/c-api.h"

#include <cctype>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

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

// rule_fsts / rule_fars are comma-separated file lists. Each entry resolves
// against the model directory unless absolute, matching the other file fields.
std::string resolveRuleList(const std::string& dir, const std::string& list) {
  if (list.empty()) {
    return list;
  }
  std::string out;
  std::stringstream ss(list);
  std::string entry;
  while (std::getline(ss, entry, ',')) {
    size_t b = entry.find_first_not_of(" \t");
    if (b == std::string::npos) {
      continue;
    }
    size_t e = entry.find_last_not_of(" \t");
    entry = entry.substr(b, e - b + 1);
    if (!out.empty()) {
      out += ",";
    }
    out += joinPath(dir, entry);
  }
  return out;
}

// What a cached recognizer was actually built with. A QNN load that failed falls
// back to CPU, while the cache key still carries the requested provider; without
// this the engine would report a provider the recognizer is not running on.
template <typename Recognizer>
struct RecognizerEntry {
  std::shared_ptr<Recognizer> recognizer;
  std::string provider;
};

using OfflineRecognizerEntry = RecognizerEntry<const SherpaOnnxOfflineRecognizer>;
using OnlineRecognizerEntry = RecognizerEntry<const SherpaOnnxOnlineRecognizer>;

ModelSingleton<OfflineRecognizerEntry> gOfflineRecognizerCache;
ModelSingleton<OnlineRecognizerEntry> gOnlineRecognizerCache;

float meanTokenConfidence(const float* logProbs, int32_t count) {
  if (logProbs == nullptr || count <= 0) {
    return 0.0f;
  }
  double sum = 0.0;
  for (int32_t i = 0; i < count; ++i) {
    sum += logProbs[i];
  }
  return static_cast<float>(std::exp(sum / count));
}

/**
 * Hotword biasing is only implemented for modified_beam_search. Rejecting the
 * configuration here avoids silently ignoring hotwords under greedy_search.
 */
void requireHotwordsCompatible(const std::string& decodingMethod, const char* what) {
  if (decodingMethod != "modified_beam_search") {
    throw std::invalid_argument(
        std::string(what) + " requires decodingMethod \"modified_beam_search\", got \"" +
        decodingMethod + "\"");
  }
}

void validateHotwordsConfig(const AsrEngineConfig& config) {
  const bool hasConfigHotwords = !config.hotwordsFile.empty() || !config.hotwordsBuf.empty();
  if (hasConfigHotwords) {
    requireHotwordsCompatible(config.decodingMethod, "hotwordsFile / hotwordsBuf");
  }
}

// Validate the model slots before the C config is built: a missing file or an
// unset required name would otherwise reach sherpa as a path it dereferences
// and segfaults on. Throws std::invalid_argument, which surfaces as a reject.
void validateAsrConfig(const AsrEngineConfig& config, bool streaming) {
  const std::string tokens = optionalModelPath(config.modelDir, config.tokensPath);
  requireRegularFile(tokens, "ASR tokens file");

  const std::string encoder = optionalModelPath(config.modelDir, config.encoder);
  const std::string decoder = optionalModelPath(config.modelDir, config.decoder);
  const std::string joiner = optionalModelPath(config.modelDir, config.joiner);
  const std::string model = optionalModelPath(config.modelDir, config.model);
  const std::string whisperEncoder = optionalModelPath(config.modelDir, config.whisperEncoder);
  const std::string whisperDecoder = optionalModelPath(config.modelDir, config.whisperDecoder);

  if (streaming) {
    requireRegularFile(encoder, "Streaming ASR encoder");
    requireRegularFile(decoder, "Streaming ASR decoder");
    requireRegularFile(joiner, "Streaming ASR joiner");
    return;
  }

  switch (config.type) {
    case AsrModelType::WHISPER:
      requireRegularFile(whisperEncoder, "Whisper encoder");
      requireRegularFile(whisperDecoder, "Whisper decoder");
      break;
    case AsrModelType::TRANSDUCER:
    case AsrModelType::CONFORMER:
      requireRegularFile(encoder, "ASR encoder");
      requireRegularFile(decoder, "ASR decoder");
      requireRegularFile(joiner, "ASR joiner");
      break;
    case AsrModelType::MOONSHINE:
      requireRegularFile(model, "Moonshine preprocessor");
      requireRegularFile(encoder, "Moonshine encoder");
      requireRegularFile(decoder, "Moonshine decoder");
      break;
    case AsrModelType::PARAFORMER:
    case AsrModelType::WENET:
    case AsrModelType::TELESPEECH:
    case AsrModelType::DOLPHIN:
    case AsrModelType::NEMO:
    case AsrModelType::SENSE_VOICE:
    case AsrModelType::ZIPFORMER:
      requireRegularFile(model, "ASR model");
      break;
  }
}

void fillTimestampsMs(AsrEngineResult& result, const float* timestamps, int32_t count) {
  if (timestamps == nullptr || count <= 0) {
    return;
  }
  result.timestamps.assign(timestamps, timestamps + count);
  for (float& t : result.timestamps) {
    t *= 1000.0f;
  }
  if (!result.timestamps.empty()) {
    result.startMs = result.timestamps.front();
  }
}

AsrEngineResult fromOfflineResult(const SherpaOnnxOfflineRecognizerResult& r, float endMs) {
  AsrEngineResult result;
  result.text = r.text ? r.text : "";
  result.endMs = endMs;
  result.score = meanTokenConfidence(r.ys_log_probs, r.count);
  fillTimestampsMs(result, r.timestamps, r.count);
  if (r.json) {
    result.json = r.json;
  }
  return result;
}

AsrEngineResult fromOnlineResult(const SherpaOnnxOnlineRecognizerResult& r) {
  AsrEngineResult result;
  result.text = r.text ? r.text : "";
  fillTimestampsMs(result, r.timestamps, r.count);
  if (r.json) {
    result.json = r.json;
  }
  return result;
}

}  // namespace

namespace {

/**
 * QNN settings in the C API live at model-config level while sherpa keeps a
 * QnnConfig per concrete model type, so they are resolved once here and copied
 * into every config we build. The strings must outlive the Create* call, hence
 * they are materialised in the caller's scope.
 */
struct QnnFields {
  std::string backend;
  std::string context;
  std::string system;
};

/** True when `value` ends with `suffix` (case sensitive, like sherpa's EndsWith). */
bool endsWith(const std::string& value, const std::string& suffix) {
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

QnnArtifactKind classifyQnnArtifactByExtension(const std::string& fileName) {
  auto suffix = [&](size_t length) {
    std::string value = fileName.size() >= length ? fileName.substr(fileName.size() - length) : std::string();
    for (char& ch : value) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return value;
  };

  if (suffix(5) == ".onnx") {
    return QnnArtifactKind::Onnx;
  }
  if (suffix(4) == ".bin") {
    return QnnArtifactKind::ContextBin;
  }
  if (suffix(3) == ".so") {
    return QnnArtifactKind::ModelSo;
  }
  return QnnArtifactKind::Unknown;
}

/**
 * Resolves a QNN file path the same way model files are resolved. Bare sonames
 * such as "libQnnHtp.so" are left untouched: they are looked up by the dynamic
 * loader, not by the filesystem, so they must not be joined to modelDir.
 */
std::string resolveQnnPath(const std::string& modelDir, const std::string& value) {
  if (value.empty() || value[0] == '/') {
    return value;
  }
  if (value.find('/') == std::string::npos && value.compare(0, 3, "lib") == 0 &&
      endsWith(value, ".so")) {
    return value;
  }
  return joinPath(modelDir, value);
}

QnnFields makeQnnFields(const AsrEngineConfig& config) {
  QnnFields out;
  if (nitro_onnx::resolveProvider(config.provider, !config.qnnBackendLib.empty()) != "qnn") {
    return out;
  }

  // Devices that carry QAIRT in their vendor image keep it outside the dynamic
  // loader search path (/vendor/lib64/qnn_<ver>), so the absolute paths found
  // by qnnLibraryPaths() are the default; callers can still override per model.
  const nitro_onnx::QnnLibraryPaths& discovered = nitro_onnx::qnnLibraryPaths();
  out.backend = !config.qnnBackendLib.empty()
                    ? resolveQnnPath(config.modelDir, config.qnnBackendLib)
                    : (discovered.backend.empty() ? "libQnnHtp.so" : discovered.backend);
  out.system = !config.qnnSystemLib.empty()
                   ? resolveQnnPath(config.modelDir, config.qnnSystemLib)
                   : (discovered.system.empty() ? "libQnnSystem.so" : discovered.system);

  const auto classify = [](const std::string& file) {
    return file.empty() ? QnnArtifactKind::Unknown : classifyQnnArtifactByExtension(file);
  };

  const auto join = [&](const std::vector<std::string>& files) {
    std::string joined;
    for (const std::string& file : files) {
      if (!joined.empty()) {
        joined += ",";
      }
      joined += resolveQnnPath(config.modelDir, file);
    }
    return joined;
  };

  std::vector<std::string> contextFiles;
  const std::vector<std::string> files = [&]() {
    switch (config.type) {
      case AsrModelType::WHISPER:
        return std::vector<std::string>{config.whisperEncoder, config.whisperDecoder};
      case AsrModelType::TRANSDUCER:
      case AsrModelType::CONFORMER:
        return std::vector<std::string>{config.encoder, config.decoder, config.joiner};
      case AsrModelType::ZIPFORMER:
        return std::vector<std::string>{config.model};
      default:
        return std::vector<std::string>{config.model};
    }
  }();

  const QnnArtifactKind first = classify(files.front());
  for (const std::string& file : files) {
    if (classify(file) != first) {
      throw std::invalid_argument(
          "Mixed QNN artifacts require every model file to use the same "
          "extension (.onnx, .bin or .so).");
    }
  }
  if (first == QnnArtifactKind::ContextBin) {
    contextFiles = files;
  }

  if (!contextFiles.empty()) {
    out.context = join(contextFiles);
  }

  return out;
}

}  // namespace

std::string AsrEngineConfig::cacheSignature() const {
  // Every field that changes what SherpaOnnxCreate*Recognizer loads belongs in
  // the key; two loads that differ only in tokens or in a Whisper / single-file
  // model path must not share a cached recognizer.
  return modelDir + "|" + std::to_string(static_cast<int>(type)) + "|" + provider + "|" +
         std::to_string(numThreads) + "|" + language + "|" + decodingMethod + "|" +
         std::to_string(maxActivePaths) + "|" + (useItn ? "1" : "0") + "|" + hotwordsFile + "|" +
         hotwordsBuf + "|" + std::to_string(hotwordsScore) + "|" + ruleFsts + "|" + ruleFars + "|" +
         qnnBackendLib + "|" + qnnSystemLib + "|" + encoder + "|" + decoder + "|" + joiner + "|" +
         tokensPath + "|" + whisperEncoder + "|" + whisperDecoder + "|" + model + "|" +
         (debug ? "debug=1" : "debug=0");
}

// ------------------------------------------------------------------------------
// Offline ASR
// ------------------------------------------------------------------------------

OfflineAsrEngine::~OfflineAsrEngine() {
  unload();
}

void OfflineAsrEngine::load(const AsrEngineConfig& config) {
  validateHotwordsConfig(config);
  validateAsrConfig(config, false);

  // Build the new recognizer before touching the current one. A model load takes
  // seconds, and clearing first would leave the engine looking unloaded for that
  // whole window; the swap at the end keeps the previous recognizer serving
  // until the replacement is ready.
  AsrEngineConfig resolved = config;
  resolved.provider =
      nitro_onnx::resolveProvider(resolved.provider, !resolved.qnnBackendLib.empty());

  auto cached = gOfflineRecognizerCache.getOrCreate(
      resolved.cacheSignature(),
      [&resolved](const std::string&) -> std::shared_ptr<OfflineRecognizerEntry> {
    SherpaOnnxOfflineRecognizerConfig c;
    std::memset(&c, 0, sizeof(c));

    // All joined paths must outlive the call to CreateOfflineRecognizer.
    std::string tokens = joinPath(resolved.modelDir, resolved.tokensPath);
    std::string whisperEncoder = joinPath(resolved.modelDir, resolved.whisperEncoder);
    std::string whisperDecoder = joinPath(resolved.modelDir, resolved.whisperDecoder);
    std::string encoder = joinPath(resolved.modelDir, resolved.encoder);
    std::string decoder = joinPath(resolved.modelDir, resolved.decoder);
    std::string joiner = joinPath(resolved.modelDir, resolved.joiner);
    std::string model = joinPath(resolved.modelDir, resolved.model);

    switch (resolved.type) {
      case AsrModelType::WHISPER:
        c.model_config.whisper.encoder = whisperEncoder.c_str();
        c.model_config.whisper.decoder = whisperDecoder.c_str();
        c.model_config.whisper.language = resolved.language.c_str();
        c.model_config.whisper.tail_paddings = 2;
        c.model_config.model_type = "whisper";
        break;
      case AsrModelType::TRANSDUCER:
      case AsrModelType::CONFORMER:
        c.model_config.transducer.encoder = encoder.c_str();
        c.model_config.transducer.decoder = decoder.c_str();
        c.model_config.transducer.joiner = joiner.c_str();
        break;
      case AsrModelType::PARAFORMER:
        c.model_config.paraformer.model = model.c_str();
        c.model_config.model_type = "paraformer";
        break;
      case AsrModelType::WENET:
        c.model_config.wenet_ctc.model = model.c_str();
        c.model_config.model_type = "wenet_ctc";
        break;
      case AsrModelType::TELESPEECH:
        c.model_config.telespeech_ctc = model.c_str();
        c.model_config.model_type = "telespeech_ctc";
        break;
      case AsrModelType::SENSE_VOICE:
        c.model_config.sense_voice.model = model.c_str();
        c.model_config.sense_voice.language = resolved.language.c_str();
        c.model_config.sense_voice.use_itn = resolved.useItn ? 1 : 0;
        c.model_config.model_type = "sense_voice";
        break;
      case AsrModelType::MOONSHINE:
        // Moonshine layout: model=preprocessor, encoder=encoder,
        // decoder=uncached_decoder (or merged_decoder when joiner is empty),
        // joiner=cached_decoder.
        c.model_config.moonshine.preprocessor = model.c_str();
        c.model_config.moonshine.encoder = encoder.c_str();
        if (joiner.empty()) {
          c.model_config.moonshine.merged_decoder = decoder.c_str();
        } else {
          c.model_config.moonshine.uncached_decoder = decoder.c_str();
          c.model_config.moonshine.cached_decoder = joiner.c_str();
        }
        c.model_config.model_type = "moonshine";
        break;
      case AsrModelType::DOLPHIN:
        c.model_config.dolphin.model = model.c_str();
        c.model_config.model_type = "dolphin";
        break;
      case AsrModelType::NEMO:
        c.model_config.nemo_ctc.model = model.c_str();
        c.model_config.model_type = "nemo";
        break;
      case AsrModelType::ZIPFORMER:
        c.model_config.zipformer_ctc.model = model.c_str();
        c.model_config.model_type = "zipformer_ctc";
        break;
    }

    c.model_config.tokens = tokens.c_str();
    c.model_config.num_threads = resolved.numThreads;
    c.model_config.debug = resolved.debug ? 1 : 0;
    c.model_config.provider = resolved.provider.c_str();
    c.decoding_method = resolved.decodingMethod.c_str();
    c.max_active_paths = resolved.maxActivePaths;

    // QNN backend/system/context settings must stay alive until
    // SherpaOnnxCreateOfflineRecognizer.
    QnnFields qnn = makeQnnFields(resolved);
    switch (resolved.type) {
      case AsrModelType::TRANSDUCER:
      case AsrModelType::CONFORMER:
        c.model_config.transducer.qnn_backend_lib = qnn.backend.c_str();
        c.model_config.transducer.qnn_context_binary = qnn.context.c_str();
        c.model_config.transducer.qnn_system_lib = qnn.system.c_str();
        break;
      case AsrModelType::PARAFORMER:
        c.model_config.paraformer.qnn_backend_lib = qnn.backend.c_str();
        c.model_config.paraformer.qnn_context_binary = qnn.context.c_str();
        c.model_config.paraformer.qnn_system_lib = qnn.system.c_str();
        break;
      case AsrModelType::NEMO:
        c.model_config.nemo_ctc.qnn_backend_lib = qnn.backend.c_str();
        c.model_config.nemo_ctc.qnn_context_binary = qnn.context.c_str();
        c.model_config.nemo_ctc.qnn_system_lib = qnn.system.c_str();
        break;
      case AsrModelType::WHISPER:
        c.model_config.whisper.qnn_backend_lib = qnn.backend.c_str();
        c.model_config.whisper.qnn_context_binary = qnn.context.c_str();
        c.model_config.whisper.qnn_system_lib = qnn.system.c_str();
        break;
      case AsrModelType::MOONSHINE:
        c.model_config.moonshine.qnn_backend_lib = qnn.backend.c_str();
        c.model_config.moonshine.qnn_context_binary = qnn.context.c_str();
        c.model_config.moonshine.qnn_system_lib = qnn.system.c_str();
        break;
      case AsrModelType::SENSE_VOICE:
        c.model_config.sense_voice.qnn_backend_lib = qnn.backend.c_str();
        c.model_config.sense_voice.qnn_context_binary = qnn.context.c_str();
        c.model_config.sense_voice.qnn_system_lib = qnn.system.c_str();
        break;
      case AsrModelType::ZIPFORMER:
        c.model_config.zipformer_ctc.qnn_backend_lib = qnn.backend.c_str();
        c.model_config.zipformer_ctc.qnn_context_binary = qnn.context.c_str();
        c.model_config.zipformer_ctc.qnn_system_lib = qnn.system.c_str();
        break;
      default:
        break;
    }

    // Optional: an unset name must stay empty (joinPath(dir, "") would hand
    // sherpa a real-but-bogus path); the guard below then leaves hotwords_file
    // nullptr, which is the only "unset" the C config understands.
    std::string hotwordsFile = optionalModelPath(resolved.modelDir, resolved.hotwordsFile);
    // SherpaOnnxOfflineRecognizerConfig has no hotwords_buf — only hotwords_file.
    // Config-level hotwordsBuf is applied at stream creation instead.
    if (!resolved.hotwordsFile.empty()) {
      c.hotwords_file = cPathOrNull(hotwordsFile);
    }
    c.hotwords_score = resolved.hotwordsScore;

    // Resolved rule lists must outlive the Create call.
    std::string ruleFsts = resolveRuleList(resolved.modelDir, resolved.ruleFsts);
    std::string ruleFars = resolveRuleList(resolved.modelDir, resolved.ruleFars);
    if (!ruleFsts.empty()) {
      c.rule_fsts = ruleFsts.c_str();
    }
    if (!ruleFars.empty()) {
      c.rule_fars = ruleFars.c_str();
    }

    const SherpaOnnxOfflineRecognizer* rec = nitro_onnx::createOrNull(
        resolved.provider, [&] { return SherpaOnnxCreateOfflineRecognizer(&c); });
    if (rec == nullptr && resolved.provider != "cpu") {
      // ONNX Runtime throws when the EP cannot initialise (a vendor NNAPI driver
      // that refuses this graph, a QNN HTP binary the device rejects); sherpa
      // turns that into nullptr and never retries on another provider, so retry
      // once on CPU instead of failing the load.
      nitro_onnx::logProviderDowngrade(resolved.provider, "cpu", "session creation failed on it");
      resolved.provider = "cpu";
      c.model_config.provider = resolved.provider.c_str();
      rec = nitro_onnx::createOrNull(
          resolved.provider, [&] { return SherpaOnnxCreateOfflineRecognizer(&c); });
    }
    if (rec == nullptr) {
      throw std::runtime_error("Failed to create offline ASR recognizer");
    }
    return std::make_shared<OfflineRecognizerEntry>(OfflineRecognizerEntry{
        std::shared_ptr<const SherpaOnnxOfflineRecognizer>(rec, SherpaOnnxDestroyOfflineRecognizer),
        resolved.provider});
  });

  if (cached == nullptr) {
    // A cache entry is only ever published with a live instance; the guard keeps
    // a future refactor from turning a miss into a null dereference.
    throw std::runtime_error("Failed to create offline ASR recognizer");
  }

  // One swap under the lock: config_ and recognizer_ change together, so a
  // concurrent recognize() can never pair a new config with the old recognizer.
  std::lock_guard<std::mutex> lock(mutex_);
  config_ = std::move(resolved);
  // The recognizer is authoritative here: a cache hit may have been created with
  // a CPU fallback, which this call never re-runs the factory to discover.
  config_.provider = cached->provider;
  recognizer_ = cached->recognizer;
}

bool OfflineAsrEngine::isLoaded() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return recognizer_ != nullptr;
}

AsrEngineResult OfflineAsrEngine::recognize(const std::vector<float>& samples) {
  return recognizeWithHotwords(samples, std::string());
}

AsrEngineResult OfflineAsrEngine::recognizeWithHotwords(
    const std::vector<float>& samples, const std::string& hotwords) {
  // Copy the shared_ptr under the lock, then decode without holding it so
  // concurrent recognize() calls can share the same const recognizer.
  std::shared_ptr<const SherpaOnnxOfflineRecognizer> recognizer;
  std::string configuredHotwords;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!hotwords.empty()) {
      requireHotwordsCompatible(config_.decodingMethod, "recognizeWithHotwords");
    }
    recognizer = recognizer_;
    // Copy the configured hotwords here: config_ may be reassigned by a
    // concurrent load(), and reading it after the lock is a data race.
    configuredHotwords = config_.hotwordsBuf;
  }
  if (recognizer == nullptr) {
    throw std::runtime_error("Offline ASR not loaded");
  }

  const SherpaOnnxOfflineStream* stream = [&]() {
    const std::string& hw = !hotwords.empty() ? hotwords : configuredHotwords;
    return hw.empty()
        ? SherpaOnnxCreateOfflineStream(recognizer.get())
        : SherpaOnnxCreateOfflineStreamWithHotwords(recognizer.get(), hw.c_str());
  }();
  AsrEngineResult result;
  nitro_onnx::guardedRun("offline recognize/decode", [&] {
    SherpaOnnxAcceptWaveformOffline(stream, 16000, samples.data(), static_cast<int32_t>(samples.size()));
    SherpaOnnxDecodeOfflineStream(recognizer.get(), stream);

    const SherpaOnnxOfflineRecognizerResult* raw = SherpaOnnxGetOfflineStreamResult(stream);
    if (raw != nullptr) {
      result = fromOfflineResult(*raw, samplesToMs(static_cast<int32_t>(samples.size())));
      SherpaOnnxDestroyOfflineRecognizerResult(raw);
    } else {
      result.endMs = samplesToMs(static_cast<int32_t>(samples.size()));
    }
  });

  SherpaOnnxDestroyOfflineStream(stream);
  return result;
}

std::vector<AsrEngineResult> OfflineAsrEngine::recognizeBatch(
    const std::vector<std::vector<float>>& samples, const std::string& hotwords) {
  std::shared_ptr<const SherpaOnnxOfflineRecognizer> recognizer;
  std::string configuredHotwords;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!hotwords.empty()) {
      requireHotwordsCompatible(config_.decodingMethod, "recognizeBatch");
    }
    recognizer = recognizer_;
    configuredHotwords = config_.hotwordsBuf;
  }
  if (recognizer == nullptr) {
    throw std::runtime_error("Offline ASR not loaded");
  }
  if (samples.empty()) {
    return {};
  }

  const std::string& hw = !hotwords.empty() ? hotwords : configuredHotwords;
  std::vector<const SherpaOnnxOfflineStream*> streams;
  streams.reserve(samples.size());
  // Owns the streams for the whole call; freed on every exit path below.
  struct StreamGuard {
    std::vector<const SherpaOnnxOfflineStream*> owned;
    ~StreamGuard() {
      for (const auto* s : owned) {
        SherpaOnnxDestroyOfflineStream(s);
      }
    }
  } guard;
  guard.owned.reserve(samples.size());
  for (size_t i = 0; i < samples.size(); ++i) {
    const auto& pcm = samples[i];
    // An offline stream without any accepted waveform makes the batched decode
    // crash inside sherpa (whisper feature extraction gets an empty buffer), so
    // reject it here instead of forwarding it.
    if (pcm.empty()) {
      throw std::invalid_argument(
          "recognizeBatch got an empty utterance at index " + std::to_string(i) +
          "; every buffer must contain audio");
    }
    const SherpaOnnxOfflineStream* stream =
        hw.empty() ? SherpaOnnxCreateOfflineStream(recognizer.get())
                   : SherpaOnnxCreateOfflineStreamWithHotwords(recognizer.get(), hw.c_str());
    if (stream == nullptr) {
      throw std::runtime_error("Failed to create offline ASR stream");
    }
    guard.owned.push_back(stream);
    SherpaOnnxAcceptWaveformOffline(stream, 16000, pcm.data(),
                                    static_cast<int32_t>(pcm.size()));
    streams.push_back(stream);
  }

  nitro_onnx::guardedRun("offline batch decode", [&] {
    SherpaOnnxDecodeMultipleOfflineStreams(recognizer.get(), streams.data(),
                                           static_cast<int32_t>(streams.size()));
  });

  std::vector<AsrEngineResult> results;
  results.reserve(samples.size());
  for (size_t i = 0; i < samples.size(); ++i) {
    const SherpaOnnxOfflineRecognizerResult* raw =
        SherpaOnnxGetOfflineStreamResult(streams[i]);
    AsrEngineResult result;
    if (raw != nullptr) {
      result = fromOfflineResult(
          *raw, samplesToMs(static_cast<int32_t>(samples[i].size())));
      SherpaOnnxDestroyOfflineRecognizerResult(raw);
    } else {
      result.endMs = samplesToMs(static_cast<int32_t>(samples[i].size()));
    }
    results.push_back(std::move(result));
  }
  return results;
}

AsrEngineResult OfflineAsrEngine::recognizeFile(const std::string& path, const ReadLimits& limits) {
  const std::vector<float> samples =
      isWavFile(path) ? readWavFile(path, limits) : readRawPcmFile(path, limits);
  return recognize(samples);
}

void OfflineAsrEngine::unload() {
  std::lock_guard<std::mutex> lock(mutex_);
  recognizer_.reset();
}

// ------------------------------------------------------------------------------
// Streaming ASR
// ------------------------------------------------------------------------------

StreamingAsrEngine::~StreamingAsrEngine() {
  unload();
}

void StreamingAsrEngine::load(
    const AsrEngineConfig& config,
    std::shared_ptr<StreamingAsrListener> listener) {
  validateHotwordsConfig(config);
  validateAsrConfig(config, true);

  // Same ordering as the offline engine: load first, swap after. Streaming adds
  // a stream bound to the recognizer, so that swap also has to happen under the
  // lock, and the new stream is created only after the old one is released.
  AsrEngineConfig resolved = config;
  resolved.provider =
      nitro_onnx::resolveProvider(resolved.provider, !resolved.qnnBackendLib.empty());

  const std::string key = resolved.cacheSignature() + "|streaming";
  auto cached = gOnlineRecognizerCache.getOrCreate(
      key, [&resolved](const std::string&) -> std::shared_ptr<OnlineRecognizerEntry> {
    SherpaOnnxOnlineRecognizerConfig c;
    std::memset(&c, 0, sizeof(c));

    std::string tokens = joinPath(resolved.modelDir, resolved.tokensPath);
    std::string encoder = joinPath(resolved.modelDir, resolved.encoder);
    std::string decoder = joinPath(resolved.modelDir, resolved.decoder);
    std::string joiner = joinPath(resolved.modelDir, resolved.joiner);

    switch (resolved.type) {
      case AsrModelType::TRANSDUCER:
      case AsrModelType::ZIPFORMER:
      case AsrModelType::CONFORMER:
        c.model_config.transducer.encoder = encoder.c_str();
        c.model_config.transducer.decoder = decoder.c_str();
        c.model_config.transducer.joiner = joiner.c_str();
        break;
      default:
        throw std::runtime_error("Streaming ASR only supports transducer / zipformer / conformer models");
    }

    c.model_config.tokens = tokens.c_str();
    c.model_config.num_threads = resolved.numThreads;
    c.model_config.debug = resolved.debug ? 1 : 0;
    c.model_config.provider = resolved.provider.c_str();
    c.decoding_method = resolved.decodingMethod.c_str();
    c.max_active_paths = resolved.maxActivePaths;
    c.enable_endpoint = 1;

    // QNN backend/system/context settings must stay alive until
    // SherpaOnnxCreateOnlineRecognizer.
    QnnFields qnn = makeQnnFields(resolved);
    c.model_config.transducer.qnn_backend_lib = qnn.backend.c_str();
    c.model_config.transducer.qnn_context_binary = qnn.context.c_str();
    c.model_config.transducer.qnn_system_lib = qnn.system.c_str();

    // Optional path, same rule as the offline config above: empty stays empty.
    std::string hotwordsFile = optionalModelPath(resolved.modelDir, resolved.hotwordsFile);
    if (!resolved.hotwordsBuf.empty()) {
      c.hotwords_buf = resolved.hotwordsBuf.c_str();
      c.hotwords_buf_size = static_cast<int32_t>(resolved.hotwordsBuf.size());
    } else if (!resolved.hotwordsFile.empty()) {
      c.hotwords_file = cPathOrNull(hotwordsFile);
    }
    c.hotwords_score = resolved.hotwordsScore;

    // Resolved rule lists must outlive the Create call.
    std::string ruleFsts = resolveRuleList(resolved.modelDir, resolved.ruleFsts);
    std::string ruleFars = resolveRuleList(resolved.modelDir, resolved.ruleFars);
    if (!ruleFsts.empty()) {
      c.rule_fsts = ruleFsts.c_str();
    }
    if (!ruleFars.empty()) {
      c.rule_fars = ruleFars.c_str();
    }

    const SherpaOnnxOnlineRecognizer* rec = nitro_onnx::createOrNull(
        resolved.provider, [&] { return SherpaOnnxCreateOnlineRecognizer(&c); });
    if (rec == nullptr && resolved.provider != "cpu") {
      // Same reasoning as OfflineAsrEngine::load: an accelerator that fails
      // inside ORT comes back as nullptr, so retry once on CPU.
      nitro_onnx::logProviderDowngrade(resolved.provider, "cpu", "session creation failed on it");
      resolved.provider = "cpu";
      c.model_config.provider = resolved.provider.c_str();
      rec = nitro_onnx::createOrNull(
          resolved.provider, [&] { return SherpaOnnxCreateOnlineRecognizer(&c); });
    }
    if (rec == nullptr) {
      throw std::runtime_error("Failed to create streaming ASR recognizer");
    }
    return std::make_shared<OnlineRecognizerEntry>(OnlineRecognizerEntry{
        std::shared_ptr<const SherpaOnnxOnlineRecognizer>(rec, SherpaOnnxDestroyOnlineRecognizer),
        resolved.provider});
  });

  if (cached == nullptr) {
    throw std::runtime_error("Failed to create streaming ASR recognizer");
  }

  std::lock_guard<std::mutex> lock(mutex_);
  config_ = std::move(resolved);
  config_.provider = cached->provider;
  listener_ = std::move(listener);
  recognizer_ = cached->recognizer;
  streamHotwords_.clear();
  stream_.reset();
  createStreamLocked(std::string());
}

bool StreamingAsrEngine::isLoaded() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return recognizer_ != nullptr && stream_ != nullptr;
}

void StreamingAsrEngine::acceptWaveform(const std::vector<float>& samples) {
  std::shared_ptr<StreamingAsrListener> listener;
  AsrEngineResult result;
  bool hasResult = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (recognizer_ == nullptr || stream_ == nullptr) {
      throw std::runtime_error("Streaming ASR not loaded");
    }
    SherpaOnnxOnlineStreamAcceptWaveform(stream_.get(), 16000, samples.data(), static_cast<int32_t>(samples.size()));

    if (SherpaOnnxIsOnlineStreamReady(recognizer_.get(), stream_.get())) {
      nitro_onnx::guardedRun("acceptWaveform/decode", [&] {
        SherpaOnnxDecodeOnlineStream(recognizer_.get(), stream_.get());
        const SherpaOnnxOnlineRecognizerResult* raw =
            SherpaOnnxGetOnlineStreamResult(recognizer_.get(), stream_.get());
        if (raw != nullptr) {
          result = fromOnlineResult(*raw);
          SherpaOnnxDestroyOnlineRecognizerResult(raw);
          hasResult = true;
        }
      });
    }
    listener = listener_.lock();
  }
  if (hasResult && listener) {
    listener->onPartialResult(result);
  }
}

AsrEngineResult StreamingAsrEngine::finalize() {
  std::shared_ptr<StreamingAsrListener> listener;
  AsrEngineResult result;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (recognizer_ == nullptr || stream_ == nullptr) {
      throw std::runtime_error("Streaming ASR not loaded");
    }
    // sherpa-onnx decodes fixed-size chunks and never pads a short final chunk;
    // Decode() asserts without a full chunk. Feed trailing silence first (the
    // convention used by sherpa-onnx's own examples) so the tail of speech lands
    // in a complete chunk, then drain only ready chunks so the frozen silence
    // remainder is dropped instead of asserted on.
    std::vector<float> tail(12800, 0.0f);  // 0.8 s at 16 kHz
    SherpaOnnxOnlineStreamAcceptWaveform(
        stream_.get(), 16000, tail.data(), static_cast<int32_t>(tail.size()));
    SherpaOnnxOnlineStreamInputFinished(stream_.get());
    nitro_onnx::guardedRun("finalize/decode", [&] {
      while (SherpaOnnxIsOnlineStreamReady(recognizer_.get(), stream_.get())) {
        SherpaOnnxDecodeOnlineStream(recognizer_.get(), stream_.get());
      }
      const SherpaOnnxOnlineRecognizerResult* raw =
          SherpaOnnxGetOnlineStreamResult(recognizer_.get(), stream_.get());
      if (raw != nullptr) {
        result = fromOnlineResult(*raw);
        SherpaOnnxDestroyOnlineRecognizerResult(raw);
      }
    });
    listener = listener_.lock();
  }
  if (listener) {
    listener->onFinalResult(result);
  }
  return result;
}

void StreamingAsrEngine::createStreamLocked(const std::string& hotwords) {
  if (recognizer_ == nullptr) {
    throw std::runtime_error("Streaming ASR not loaded");
  }
  stream_ = std::shared_ptr<const SherpaOnnxOnlineStream>(
      hotwords.empty()
          ? SherpaOnnxCreateOnlineStream(recognizer_.get())
          : SherpaOnnxCreateOnlineStreamWithHotwords(recognizer_.get(), hotwords.c_str()),
      SherpaOnnxDestroyOnlineStream);
  streamHotwords_ = hotwords;
}

void StreamingAsrEngine::setHotwords(const std::string& hotwords) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!hotwords.empty()) {
    requireHotwordsCompatible(config_.decodingMethod, "setHotwords");
  }
  if (recognizer_ == nullptr) {
    throw std::runtime_error("Streaming ASR not loaded");
  }
  createStreamLocked(hotwords);
}

void StreamingAsrEngine::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (recognizer_ != nullptr) {
    createStreamLocked(streamHotwords_);
  }
}

void StreamingAsrEngine::unload() {
  std::lock_guard<std::mutex> lock(mutex_);
  stream_.reset();
  recognizer_.reset();
  listener_.reset();
}

}  // namespace margelo::nitro::onnx::speech
