// ------------------------------------------------------------------------------
// TtsImpl.cpp
// ------------------------------------------------------------------------------
#include "Tts.hpp"

#include "AudioUtils.hpp"
#include "SpeakerEngine.hpp"

#include <NitroModules/ArrayBuffer.hpp>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace margelo::nitro::onnx::speech {

namespace {

static_assert(std::endian::native == std::endian::little, "WAV writer assumes little-endian targets");

TtsResult toTtsResult(const TtsEngineResult& native) {
  std::vector<uint8_t> bytes = floatVectorToBytes(native.samples);
  return TtsResult(
      ArrayBuffer::move(std::move(bytes)),
      static_cast<double>(native.sampleRate),
      native.durationMs);
}

/**
 * Copy a JS reference clip into a plain struct. Must run on the JS thread:
 * Promise::async executes on a background pool, and Nitro forbids synchronous
 * size()/data() access to an ArrayBuffer held inside a hybrid struct there.
 */
std::optional<TtsReferenceAudio> toNativeReference(const std::optional<TtsReference>& reference) {
  if (!reference.has_value()) {
    return std::nullopt;
  }
  const TtsReference& ref = reference.value();
  if (ref.samples == nullptr || ref.samples->size() == 0) {
    throw std::invalid_argument("reference.samples must not be empty");
  }
  TtsReferenceAudio audio;
  audio.samples = bytesToFloatVector(ref.samples->data(), ref.samples->size());
  audio.sampleRate = ref.sampleRate.has_value() && ref.sampleRate.value() > 0
                         ? static_cast<int32_t>(ref.sampleRate.value())
                         : 16000;
  audio.text = ref.text.value_or("");
  return audio;
}

TtsGenOptions toNativeOptions(const std::optional<TtsGenerationOptions>& options) {
  TtsGenOptions native;
  if (!options.has_value()) {
    return native;
  }
  const TtsGenerationOptions& src = options.value();
  if (src.silenceScale.has_value()) {
    const double v = src.silenceScale.value();
    if (!std::isfinite(v) || v < 0.0) {
      throw std::invalid_argument("silenceScale must be a finite non-negative number");
    }
    native.silenceScale = static_cast<float>(v);
  }
  if (src.numSteps.has_value()) {
    const double v = src.numSteps.value();
    if (!std::isfinite(v) || v < 0.0 || v > 1000.0) {
      throw std::invalid_argument("numSteps must be a finite number in [0, 1000]");
    }
    native.numSteps = static_cast<int32_t>(v);
  }
  native.extra = src.extra.value_or("");
  return native;
}

}  // namespace

/**
 * Bridges engine progress callbacks into the JS `onAudioChunk` property. The
 * callback is dispatched from the inference thread, exactly like the VAD and
 * streaming ASR listeners.
 */
namespace {

class ChunkBridge final : public TtsProgressListener {
 public:
  explicit ChunkBridge(Tts* self) : self_(self) {}

  bool onAudioChunk(const std::vector<float>& samples, float progress) override {
    auto callback = self_->getOnAudioChunk();
    if (!callback.has_value()) {
      return true;
    }
    std::vector<uint8_t> bytes = floatVectorToBytes(samples);
    callback.value()(TtsAudioChunk(
        ArrayBuffer::move(std::move(bytes)), static_cast<double>(progress)));
    return true;
  }

 private:
  Tts* self_;
};

}  // namespace

Tts::Tts() : HybridObject(TAG) {}

std::optional<std::function<void(const TtsAudioChunk& /* chunk */)>> Tts::getOnAudioChunk() {
  std::lock_guard<std::mutex> lock(callbackMutex_);
  return onAudioChunk_;
}

void Tts::setOnAudioChunk(
    const std::optional<std::function<void(const TtsAudioChunk& /* chunk */)>>& onAudioChunk) {
  std::lock_guard<std::mutex> lock(callbackMutex_);
  onAudioChunk_ = onAudioChunk;
}

Tts::~Tts() {
  engine_.unload();
}

std::shared_ptr<Promise<void>> Tts::load(const TtsModelConfig& config) {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<Tts>(), config, ticket]() {
      // Call order, not pool order: an unload issued after this load must not run
      // first and resolve while this engine is still being installed.
      auto turn = self->loadOrder_.wait(ticket);

      TtsEngineConfig native;
      native.type = static_cast<TtsModelType>(config.type);
      native.modelDir = config.modelDir;
      native.model = config.model.value_or("");
      native.acousticModel = config.acousticModel.value_or("");
      native.vocoder = config.vocoder.value_or("");
      native.tokens = config.tokens.value_or("");
      native.lexicon = config.lexicon.value_or("");
      native.voices = config.voices.value_or("");
      native.espeakNgData = config.espeakNgData.value_or("");
      native.dictDir = config.dictDir.value_or("");
      native.lmMain = config.lmMain.value_or("");
      native.lmFlow = config.lmFlow.value_or("");
      native.textConditioner = config.textConditioner.value_or("");
      native.pocketEncoder = config.pocketEncoder.value_or("");
      native.pocketDecoder = config.pocketDecoder.value_or("");
      native.vocabJson = config.vocabJson.value_or("");
      native.tokenScoresJson = config.tokenScoresJson.value_or("");
      native.zipvoiceEncoder = config.zipvoiceEncoder.value_or("");
      native.zipvoiceDecoder = config.zipvoiceDecoder.value_or("");
      native.config = config.config.value_or("");
      native.numThreads = static_cast<int32_t>(config.numThreads.value_or(2));
      native.outputSampleRate = static_cast<int32_t>(config.outputSampleRate.value_or(16000.0));
      native.speakerId = static_cast<int32_t>(config.speakerId.value_or(0.0));
      native.speed = static_cast<float>(config.speed.value_or(1.0));
      native.ruleFsts = config.ruleFsts.value_or("");
      native.ruleFars = config.ruleFars.value_or("");
      native.debug = config.debug.value_or(false);
      // "coreml"/"qnn"/"nnapi" are opt-in; the default stays "cpu".
      native.provider = config.provider.value_or("cpu");
      self->engine_.load(native);
    });
  } catch (...) {
    // The task never reached the pool: the turn has to be ended by hand,
    // or every later ticket waits for a turn that will never finish.
    loadOrder_.skip(ticket);
    throw;
  }
}

bool Tts::isLoaded() {
  return engine_.isLoaded();
}

std::shared_ptr<Promise<TtsResult>> Tts::synthesize(
    const std::string& text,
    std::optional<double> speed,
    const std::optional<TtsReference>& reference,
    const std::optional<TtsGenerationOptions>& options) {
  // Copy the reference samples on the JS thread. Promise::async runs on a
  // background pool, and Nitro forbids synchronous size()/data() access to an
  // ArrayBuffer held inside a hybrid struct off the JS thread (unlike a
  // direct method arg). Only the copied vector reaches the async body.
  auto nativeRef = toNativeReference(reference);
  const TtsGenOptions nativeOptions = toNativeOptions(options);

  return Promise<TtsResult>::async(
      [self = shared_cast<Tts>(), text, speed, nativeRef = std::move(nativeRef), nativeOptions]() {
        if (text.empty()) {
          throw std::invalid_argument("TTS text must not be empty");
        }
        float spd = speed.has_value() ? static_cast<float>(speed.value()) : -1.0f;
        ChunkBridge bridge(self.get());
        return toTtsResult(self->engine_.synthesize(
            text, -1, spd, nativeRef.has_value() ? &nativeRef.value() : nullptr, nullptr,
            &nativeOptions, &bridge));
      });
}

std::shared_ptr<Promise<TtsResult>> Tts::synthesizePhonemes(
    const std::vector<std::vector<double>>& phonemeCodepoints,
    std::optional<double> speed,
    const std::optional<TtsReference>& reference,
    const std::optional<TtsGenerationOptions>& options) {
  if (phonemeCodepoints.empty()) {
    throw std::invalid_argument("phonemeCodepoints must not be empty");
  }
  std::vector<std::vector<int32_t>> codepoints;
  codepoints.reserve(phonemeCodepoints.size());
  for (const auto& sentence : phonemeCodepoints) {
    if (sentence.empty()) {
      throw std::invalid_argument("every phonemeCodepoints sentence must be non-empty");
    }
    std::vector<int32_t> converted;
    converted.reserve(sentence.size());
    for (double codepoint : sentence) {
      // NaN/Inf would make static_cast<int32_t> undefined behaviour, so reject
      // anything that is not a finite codepoint in range.
      if (!std::isfinite(codepoint) || codepoint < 0.0 || codepoint > 0x10FFFF) {
        throw std::invalid_argument("phonemeCodepoints values must be Unicode codepoints (0..0x10FFFF)");
      }
      converted.push_back(static_cast<int32_t>(codepoint));
    }
    codepoints.push_back(std::move(converted));
  }

  auto nativeRef = toNativeReference(reference);
  const TtsGenOptions nativeOptions = toNativeOptions(options);

  return Promise<TtsResult>::async(
      [self = shared_cast<Tts>(), codepoints = std::move(codepoints), speed,
       nativeRef = std::move(nativeRef), nativeOptions]() {
        float spd = speed.has_value() ? static_cast<float>(speed.value()) : -1.0f;
        ChunkBridge bridge(self.get());
        return toTtsResult(self->engine_.synthesize(
            "", -1, spd, nativeRef.has_value() ? &nativeRef.value() : nullptr, &codepoints,
            &nativeOptions, &bridge));
      });
}

std::shared_ptr<Promise<TtsResult>> Tts::synthesizeWithSpeaker(
    const std::string& text,
    const std::string& speakerId,
    std::optional<double> speed,
    const std::optional<std::string>& referenceText,
    const std::optional<TtsGenerationOptions>& options) {
  const TtsGenOptions nativeOptions = toNativeOptions(options);

  return Promise<TtsResult>::async(
      [self = shared_cast<Tts>(), text, speakerId, speed, referenceText, nativeOptions]() {
        ChunkBridge bridge(self.get());
        if (text.empty()) {
          throw std::invalid_argument("TTS text must not be empty");
        }
        if (speakerId.empty()) {
          throw std::invalid_argument("speakerId must not be empty");
        }
        float spd = speed.has_value() ? static_cast<float>(speed.value()) : -1.0f;
        const std::string refText = referenceText.value_or("");

        // Numeric IDs are model-internal speaker indices (Kokoro / VITS multi-speaker).
        int32_t sid = -1;
        if (tryParseSpeakerIndex(speakerId, sid)) {
          return toTtsResult(self->engine_.synthesize(text, sid, spd, nullptr, nullptr,
                                                     &nativeOptions, &bridge));
        }

        // String IDs refer to registered speakers (voice-cloning path).
        const SpeakerEngineRegisteredSpeaker record =
            readSpeakerRecord(speakerId, speakerFilePath(speakerId));
        if (!record.referenceAudio.empty()) {
          TtsReferenceAudio reference;
          reference.samples = record.referenceAudio;
          reference.sampleRate =
              record.referenceSampleRate > 0 ? record.referenceSampleRate : 16000;
          reference.text = refText;
          return toTtsResult(self->engine_.synthesize(text, -1, spd, &reference, nullptr,
                                                     &nativeOptions, &bridge));
        }

        throw std::invalid_argument(
            "Speaker \"" + speakerId + "\" was registered from an embedding only. "
            "Zero-shot TTS needs reference audio — use registerSpeakerFromFile(). "
            "For multi-speaker models (kokoro/vits), pass a numeric speaker index instead.");
      });
}

std::shared_ptr<Promise<void>> Tts::saveWav(const TtsResult& result, const std::string& path) {
  // Snapshot the samples on the JS thread: `result` is a hybrid struct holding
  // an ArrayBuffer, and its size()/data() must not be touched from the
  // background pool that Promise::async runs on. Only the copied byte vector
  // crosses the boundary.
  const auto sampleRate = static_cast<uint32_t>(result.sampleRate);
  std::vector<uint8_t> pcmBytes;
  if (result.samples != nullptr) {
    const uint8_t* bytes = result.samples->data();
    pcmBytes.assign(bytes, bytes + result.samples->size());
  }

  return Promise<void>::async([pcmBytes = std::move(pcmBytes), path, sampleRate]() {
    const uint16_t numChannels = 1;
    const uint16_t bitsPerSample = 32;
    const uint16_t audioFormat = 3; // IEEE float

    const uint32_t dataByteCount = static_cast<uint32_t>(pcmBytes.size());

    const uint32_t byteRate = sampleRate * numChannels * bitsPerSample / 8;
    const uint16_t blockAlign = numChannels * bitsPerSample / 8;
    const uint32_t chunkSize = 36 + dataByteCount;

    std::ofstream file(path, std::ios::binary);
    if (!file) {
      throw std::runtime_error("Cannot open file for writing: " + path);
    }

    // RIFF header
    file.write("RIFF", 4);
    file.write(reinterpret_cast<const char*>(&chunkSize), 4);
    file.write("WAVE", 4);

    // fmt chunk
    file.write("fmt ", 4);
    uint32_t fmtSize = 16;
    file.write(reinterpret_cast<const char*>(&fmtSize), 4);
    file.write(reinterpret_cast<const char*>(&audioFormat), 2);
    file.write(reinterpret_cast<const char*>(&numChannels), 2);
    file.write(reinterpret_cast<const char*>(&sampleRate), 4);
    file.write(reinterpret_cast<const char*>(&byteRate), 4);
    file.write(reinterpret_cast<const char*>(&blockAlign), 2);
    file.write(reinterpret_cast<const char*>(&bitsPerSample), 2);

    // data chunk
    file.write("data", 4);
    file.write(reinterpret_cast<const char*>(&dataByteCount), 4);
    file.write(reinterpret_cast<const char*>(pcmBytes.data()), static_cast<std::streamsize>(dataByteCount));
  });
}

std::shared_ptr<Promise<void>> Tts::unload() {
  const auto ticket = loadOrder_.next();
  try {
    return Promise<void>::async([self = shared_cast<Tts>(), ticket]() {
      // An unload waits for the load issued before it; see LoadOrder.
      auto turn = self->loadOrder_.wait(ticket);
      self->engine_.unload();
    });
  } catch (...) {
    // The task never reached the pool: the turn has to be ended by hand,
    // or every later ticket waits for a turn that will never finish.
    loadOrder_.skip(ticket);
    throw;
  }
}

}  // namespace margelo::nitro::onnx::speech
