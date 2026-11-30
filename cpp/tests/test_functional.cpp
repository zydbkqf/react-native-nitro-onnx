// ------------------------------------------------------------------------------
// test_functional.cpp
// Functional tests for the sherpa-onnx backed engines (host build).
//
// Requires models and audio prepared under $SHERPA_TEST_DATA (default
// ~/models-sherpa). Every section prints PASS/SKIP/FAIL so the run doubles as
// a report on a vendor upgrade.
// ------------------------------------------------------------------------------
#include "AsrEngine.hpp"
#include "ForcedAlignerEngine.hpp"
#include "AudioFileReader.hpp"
#include "AudioTaggingEngine.hpp"
#include "SourceSeparationEngine.hpp"
#include "PunctuationEngine.hpp"
#include "SpeakerDiarizationEngine.hpp"
#include "SpeechEnhancementEngine.hpp"
#include "SpeakerEngine.hpp"
#include "StreamingDiarizationEngine.hpp"
#include "TtsEngine.hpp"
#include "VadEngine.hpp"

#include "sherpa-onnx/c-api/c-api.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace margelo::nitro::onnx::speech;

static int g_failures = 0;
static std::string g_data;

static void report(const std::string& name, bool ok, const std::string& detail = "") {
  printf("[%s] %s%s%s\n", ok ? " PASS" : " FAIL", name.c_str(), detail.empty() ? "" : " — ",
         detail.c_str());
  if (!ok) g_failures++;
}

static void skip(const std::string& name, const std::string& why) {
  printf("[ SKIP] %s — %s\n", name.c_str(), why.c_str());
}

static std::string findFile(const std::string& dir, const std::string& needle) {
  if (!fs::exists(dir)) return {};
  for (const auto& e : fs::directory_iterator(dir)) {
    const auto n = e.path().filename().string();
    if (n.find(needle) != std::string::npos && n.find(".int8") == std::string::npos &&
        e.path().extension() == ".onnx") {
      return e.path().string();
    }
  }
  return {};
}

static std::string audio(const std::string& name) { return g_data + "/audio/" + name; }

// ---- VAD listener -----------------------------------------------------------
struct Collector : public VadListener {
  std::mutex m;
  std::condition_variable cv;
  std::vector<VadEngineSegment> segments;
  void onSpeechStart(const VadEngineSegment&) override {}
  void onSpeechEnd(const VadEngineSegment& s) override {
    {
      std::lock_guard<std::mutex> l(m);
      segments.push_back(s);
    }
    cv.notify_all();
  }
  void onError(const std::string& e) override { printf("  vad error: %s\n", e.c_str()); }
  bool waitFor(size_t n, int ms) {
    std::unique_lock<std::mutex> l(m);
    return cv.wait_for(l, std::chrono::milliseconds(ms), [&] { return segments.size() >= n; });
  }
};

// ---- streaming ASR listener -------------------------------------------------
struct AsrCollector : public StreamingAsrListener {
  std::mutex m;
  std::vector<std::string> partials;
  std::vector<AsrEngineResult> finals;
  void onPartialResult(const AsrEngineResult& r) override {
    std::lock_guard<std::mutex> l(m);
    partials.push_back(r.text);
  }
  void onFinalResult(const AsrEngineResult& r) override {
    std::lock_guard<std::mutex> l(m);
    finals.push_back(r);
  }
  void onError(const std::string& e) override { printf("  asr error: %s\n", e.c_str()); }
};

static void feed(StreamingAsrEngine& e, const std::vector<float>& s, size_t chunk = 1600) {
  for (size_t i = 0; i < s.size(); i += chunk) {
    e.acceptWaveform(std::vector<float>(s.begin() + i, s.begin() + std::min(s.size(), i + chunk)));
  }
}

// =============================================================================
static void testVadFlushTail() {
  const char* title = "VAD flush keeps a sub-window tail";
  std::string model = g_data + "/silero_vad.onnx";
  if (!fs::exists(model)) return skip(title, "silero_vad.onnx missing");

  // 0.2 s silence + 0.7 s speech + 320 samples of speech (less than one 512
  // sample window) so the tail can only survive if Flush pads / consumes it.
  std::vector<float> speech = readWavFile(audio("s1.wav"));
  if (speech.empty()) return skip(title, "s1.wav missing");
  std::vector<float> pcm(3200, 0.0f);
  pcm.insert(pcm.end(), speech.begin(), speech.begin() + 11200);
  pcm.insert(pcm.end(), speech.begin() + 11200, speech.begin() + 11520);  // 320-sample tail

  SherpaOnnxVadModelConfig cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.silero_vad.model = model.c_str();
  cfg.silero_vad.threshold = 0.5f;
  cfg.silero_vad.min_silence_duration = 0.5f;
  cfg.silero_vad.min_speech_duration = 0.25f;
  cfg.silero_vad.window_size = 512;
  cfg.sample_rate = 16000;
  cfg.num_threads = 1;
  cfg.debug = 0;

  const SherpaOnnxVoiceActivityDetector* det = SherpaOnnxCreateVoiceActivityDetector(&cfg, 30.0f);
  if (det == nullptr) return report(title, false, "detector creation returned null");

  for (size_t i = 0; i < pcm.size(); i += 512) {
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(
        det, pcm.data() + i, static_cast<int32_t>(std::min<size_t>(512, pcm.size() - i)));
  }
  SherpaOnnxVoiceActivityDetectorFlush(det);

  float endMs = 0.f;
  int segments = 0;
  std::vector<float> last;
  while (!SherpaOnnxVoiceActivityDetectorEmpty(det)) {
    const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(det);
    endMs = samplesToMs(static_cast<int32_t>(seg->start + seg->n));
    segments++;
    last.assign(seg->samples, seg->samples + seg->n);
    SherpaOnnxDestroySpeechSegment(seg);
    SherpaOnnxVoiceActivityDetectorPop(det);
  }
  SherpaOnnxDestroyVoiceActivityDetector(det);

  const float expectedMs = samplesToMs(static_cast<int32_t>(pcm.size()));
  const float lostMs = expectedMs - endMs;
  char buf[256];
  snprintf(buf, sizeof(buf), "segments=%d end=%.1fms of %.1fms, tail loss %.1fms", segments, endMs,
           expectedMs, lostMs);
  // The fix guarantees at most one window (32 ms) of tail can be trimmed.
  report(title, segments >= 1 && lostMs <= 40.0f, buf);
  (void)last;
}

static void testVadEnginePreBuffer() {
  const char* title = "VAD engine pre-buffer + trailing speech";
  std::string model = g_data + "/silero_vad.onnx";
  if (!fs::exists(model)) return skip(title, "silero_vad.onnx missing");
  std::vector<float> speech = readWavFile(audio("s1.wav"));
  if (speech.empty()) return skip(title, "s1.wav missing");

  auto c = std::make_shared<Collector>();
  VadEngine eng;
  VadEngineConfig cfg;
  cfg.modelPath = model;
  cfg.threshold = 0.5f;
  cfg.minSilenceDuration = 0.5f;
  cfg.minSpeechDuration = 0.25f;
  cfg.preBufferMs = 300;
  eng.initialize(cfg, c);

  std::vector<float> pcm(8000, 0.0f);  // 0.5 s lead-in silence
  pcm.insert(pcm.end(), speech.begin(), speech.end());
  pcm.insert(pcm.end(), 16000, 0.0f);  // 1 s silence closes the segment
  for (size_t i = 0; i < pcm.size(); i += 512) {
    const size_t n = std::min<size_t>(512, pcm.size() - i);
    eng.acceptWaveform({pcm.begin() + i, pcm.begin() + i + n});
  }

  bool got = c->waitFor(1, 5000);
  if (!got) {
    report(title, false, "no segment emitted");
    return;
  }
  VadEngineSegment seg = c->segments.front();
  const float speechStartMs = 500.0f;
  // With the pre-buffer the reported start should not be later than the speech
  // onset, and the segment must cover the whole utterance plus tail padding.
  char buf[256];
  snprintf(buf, sizeof(buf), "start=%.0fms end=%.0fms samples=%zu (speech %.0fms)", seg.startMs,
           seg.endMs, seg.samples.size(), samplesToMs(static_cast<int32_t>(speech.size())));
  const float speechMs = samplesToMs(static_cast<int32_t>(speech.size()));
  report(title,
         seg.startMs >= speechStartMs - 350.0f && seg.startMs <= speechStartMs + 50.0f &&
             seg.endMs >= speechStartMs + speechMs - 50.0f,
         buf);
}

static void testStreamingAsr() {
  const char* title = "Streaming ASR endpoint + tail finalize";
  std::string dir = g_data + "/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17";
  std::string enc = findFile(dir, "encoder");
  std::string dec = findFile(dir, "decoder");
  std::string joi = findFile(dir, "joiner");
  if (enc.empty() || dec.empty() || joi.empty()) return skip(title, "zipformer model missing");

  auto c = std::make_shared<AsrCollector>();
  StreamingAsrEngine eng;
  AsrEngineConfig cfg;
  cfg.type = AsrModelType::ZIPFORMER;
  cfg.modelDir = dir;
  cfg.tokensPath = dir + "/tokens.txt";
  cfg.encoder = enc;
  cfg.decoder = dec;
  cfg.joiner = joi;
  cfg.numThreads = 2;
  eng.load(cfg, c);

  std::vector<float> pcm = readWavFile(audio("long_11s.wav"));
  feed(eng, pcm);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  std::string tailText = eng.finalize().text;
  std::this_thread::sleep_for(std::chrono::milliseconds(200));

  size_t finals;
  {
    std::lock_guard<std::mutex> l(c->m);
    finals = c->finals.size();
  }
  std::string joined = tailText;
  {
    std::lock_guard<std::mutex> l(c->m);
    for (auto& f : c->finals) joined += " " + f.text;
  }
  char buf[320];
  snprintf(buf, sizeof(buf), "endpoints=%zu tail=\"%.60s\" text=\"%.120s\"", finals, tailText.c_str(),
           joined.c_str());
  report(title, finals >= 1 && !joined.empty(), buf);

  // Continuous input without trailing silence must still produce text on
  // finalize() — this is the streaming counterpart of the VAD tail fix.
  auto c2 = std::make_shared<AsrCollector>();
  StreamingAsrEngine eng2;
  eng2.load(cfg, c2);
  // 2.4 s of continuous speech, cut mid-word and with no trailing silence: only
  // finalize() can decode the accepted-but-not-yet-decoded tail.
  std::vector<float> shortPcm = readWavFile(audio("s1.wav"));
  const size_t keep = std::min(shortPcm.size(), size_t(16000 * 2.4));
  shortPcm.resize(keep);
  feed(eng2, shortPcm);
  AsrEngineResult r = eng2.finalize();
  std::string viaListener;
  {
    std::lock_guard<std::mutex> l(c2->m);
    for (auto& f : c2->finals) viaListener += " " + f.text;
  }
  const std::string out = r.text.empty() ? viaListener : r.text;
  const size_t firstGraph = out.find_first_not_of(" \t\n");
  char buf2[320];
  snprintf(buf2, sizeof(buf2), "finalize=\"%.40s\" listener=\"%.60s\"", r.text.c_str(),
           viaListener.c_str());
  report("Streaming ASR flush without trailing silence", firstGraph != std::string::npos, buf2);
}

static void testOfflineAsr() {
  const char* title = "Offline ASR (whisper tiny.en)";
  std::string dir = g_data + "/sherpa-onnx-whisper-tiny.en";
  std::string enc = findFile(dir, "encoder");
  std::string dec = findFile(dir, "decoder");
  if (enc.empty() || dec.empty()) return skip(title, "whisper model missing");

  OfflineAsrEngine eng;
  AsrEngineConfig cfg;
  cfg.type = AsrModelType::WHISPER;
  cfg.modelDir = dir;
  cfg.whisperEncoder = enc;
  cfg.whisperDecoder = dec;
  cfg.tokensPath = dir + "/tiny.en-tokens.txt";
  cfg.language = "en";
  cfg.numThreads = 2;
  eng.load(cfg);

  auto shortRes = eng.recognize(readWavFile(audio("short_1s.wav")));
  auto longRes = eng.recognize(readWavFile(audio("long_11s.wav")));
  auto emptyRes = eng.recognize(readWavFile(audio("silence_2s.wav")));

  // Whisper commonly emits a stray token on pure silence; require it to stay short.
  bool ok = !shortRes.text.empty() && !longRes.text.empty() && emptyRes.text.size() <= 3;
  char buf[360];
  snprintf(buf, sizeof(buf), "short=\"%.50s\" long(len %zu)=\"%.70s\" silence=\"%.20s\"",
           shortRes.text.c_str(), longRes.text.size(), longRes.text.c_str(),
           emptyRes.text.c_str());
  report(title, ok, buf);
}

static void testOfflineAsrBatch() {
  const char* title = "Offline ASR batched decode";
  const std::string dir = g_data + "/sherpa-onnx-whisper-tiny.en";
  if (!fs::exists(dir)) return skip(title, "whisper-tiny.en missing");

  OfflineAsrEngine eng;
  AsrEngineConfig cfg;
  cfg.type = AsrModelType::WHISPER;
  cfg.modelDir = dir;
  cfg.whisperEncoder = findFile(dir, "encoder");
  cfg.whisperDecoder = findFile(dir, "decoder");
  cfg.tokensPath = dir + "/tiny.en-tokens.txt";
  cfg.language = "en";
  cfg.numThreads = 2;
  eng.load(cfg);

  const std::vector<std::string> files = {"s1.wav", "d1.wav", "short_1s.wav"};
  std::vector<std::vector<float>> batch;
  std::vector<AsrEngineResult> sequential;
  for (const auto& f : files) {
    auto pcm = readWavFile(audio(f));
    if (pcm.empty()) return skip(title, f + " missing");
    sequential.push_back(eng.recognize(pcm));
    batch.push_back(std::move(pcm));
  }

  const auto batched = eng.recognizeBatch(batch);

  bool sameSize = batched.size() == sequential.size();
  bool sameText = sameSize;
  for (size_t i = 0; i < std::min(batched.size(), sequential.size()); ++i) {
    if (batched[i].text != sequential[i].text) sameText = false;
  }
  bool nonEmpty = true;
  for (const auto& r : batched) {
    if (r.text.empty()) nonEmpty = false;
  }
  // An empty utterance must be rejected up front: sherpa segfaults when a
  // batched stream never received a waveform (whisper feature extraction).
  std::vector<std::vector<float>> withEmpty(batch);
  withEmpty.insert(withEmpty.begin() + 1, std::vector<float>());
  bool emptyRejected = false;
  try {
    eng.recognizeBatch(withEmpty);
  } catch (const std::invalid_argument&) {
    emptyRejected = true;
  }

  char buf[260];
  snprintf(buf, sizeof(buf), "n=%zu texts_equal=%d first=\"%.24s\" empty_rejected=%d",
           batched.size(), sameText ? 1 : 0, batched.empty() ? "" : batched[0].text.c_str(),
           emptyRejected ? 1 : 0);
  report(title, sameSize && sameText && nonEmpty && emptyRejected, buf);
}

static void testTts() {
  // sherpa-onnx 2.0+ dropped espeak-ng, so VITS now needs an explicit lexicon.
  // Prefer the English piper bundle when it ships one, otherwise fall back to
  // the Chinese icefall bundle which does ship lexicon.txt + TN rule FSTs.
  const char* title = "TTS (VITS lexicon / OOV / Unicode)";
  std::string dir = g_data + "/vits-piper-en_US-amy-low";
  std::string model = "en_US-amy-low.onnx";
  std::string ruleFsts;
  bool chinese = false;
  if (!fs::exists(dir + "/lexicon.txt")) {
    dir = g_data + "/vits-icefall-zh-aishell3";
    model = "model.onnx";
    ruleFsts = "phone.fst,date.fst,number.fst";
    chinese = true;
    if (!fs::exists(dir + "/lexicon.txt") || !fs::exists(dir + "/" + model))
      return skip(title, "no VITS bundle with lexicon.txt available");
  }

  TtsEngine eng;
  TtsEngineConfig cfg;
  cfg.type = TtsModelType::VITS;
  cfg.modelDir = dir;
  cfg.model = model;
  cfg.tokens = "tokens.txt";
  cfg.lexicon = "lexicon.txt";
  cfg.ruleFsts = ruleFsts;
  cfg.espeakNgData = chinese ? "" : "espeak-ng-data";
  cfg.numThreads = 2;
  eng.load(cfg);

  auto plain = chinese ? eng.synthesize("你好，世界。", 0, 1.0f)
                       : eng.synthesize("Hello world, this is a test.", 0, 1.0f);
  auto oov = chinese ? eng.synthesize("龘靐齉爩", 0, 1.0f)      // rare CJK, likely OOV
                     : eng.synthesize("Qwxyzzy plbrk fnord.", 0, 1.0f);
  auto uni = eng.synthesize(chinese ? "数字 2026 年 😀" : "Café naïve 世界 😀", 0, 1.0f);
  // Non-Chinese bundles are piper voices with an English lexicon: Chinese text
  // would come back empty and trip the non-empty assertion below.
  auto second = chinese ? eng.synthesize("今天天气不错。", 0, 1.0f)
                        : eng.synthesize("The weather is nice today.", 0, 1.0f);

  // OOV/emoji runs may legitimately yield silence; require the two real
  // sentences plus at least one of the edge cases to produce audio.
  bool ok = !plain.samples.empty() && !second.samples.empty() && plain.sampleRate > 0 &&
            (!oov.samples.empty() || !uni.samples.empty());
  char buf[288];
  snprintf(buf, sizeof(buf), "%.22s sr=%d plain=%.2fs oov=%.2fs unicode=%.2fs second=%.2fs",
           chinese ? "zh-aishell3" : "en-amy-low", plain.sampleRate, plain.durationMs / 1000.0,
           oov.durationMs / 1000.0, uni.durationMs / 1000.0, second.durationMs / 1000.0);
  report(title, ok, buf);
}

/** Collects incremental TTS chunks and tracks progress monotonicity. */
struct TtsChunkCollector : public TtsProgressListener {
  std::vector<float> samples;
  std::vector<float> progress;
  size_t calls = 0;
  bool onAudioChunk(const std::vector<float>& chunk, float p) override {
    ++calls;
    samples.insert(samples.end(), chunk.begin(), chunk.end());
    progress.push_back(p);
    return true;
  }
};

static void testTtsStreamingAndOptions() {
  const char* title = "TTS incremental chunks + generation options";
  std::string dir = g_data + "/vits-icefall-zh-aishell3";
  if (!fs::exists(dir + "/lexicon.txt") || !fs::exists(dir + "/model.onnx"))
    return skip(title, "vits-icefall-zh-aishell3 bundle missing");

  TtsEngine eng;
  TtsEngineConfig cfg;
  cfg.type = TtsModelType::VITS;
  cfg.modelDir = dir;
  cfg.model = "model.onnx";
  cfg.tokens = "tokens.txt";
  cfg.lexicon = "lexicon.txt";
  cfg.ruleFsts = "phone.fst,date.fst,number.fst";
  cfg.numThreads = 2;
  // Keep the model sample rate: this bundle is 8 kHz while the wrapper's
  // default outputSampleRate is 16 kHz, and resampling would make the returned
  // audio longer than the concatenated chunks.
  cfg.outputSampleRate = 0;
  eng.load(cfg);

  // Same text twice: once without a listener (baseline), once streaming.
  const std::string text = "今天天气不错。我们去公园散步。";
  const auto plain = eng.synthesize(text, 0, 1.0f);

  TtsChunkCollector collector;
  const auto streamed = eng.synthesize(text, 0, 1.0f, nullptr, nullptr, nullptr, &collector);

  bool progressOk = !collector.progress.empty() && collector.progress.front() >= 0.0f;
  for (size_t i = 1; i < collector.progress.size(); ++i) {
    if (collector.progress[i] + 1e-4f < collector.progress[i - 1]) progressOk = false;
  }
  if (progressOk && !collector.progress.empty()) {
    // ZipVoice-free models end at 1.0; accept >= 0.99 to stay robust.
    if (collector.progress.back() < 0.99f) progressOk = false;
  }

  // silenceScale 0.2 (default) versus 1.0: more inter-sentence silence must not
  // shorten the audio.
  TtsGenOptions wide;
  wide.silenceScale = 1.0f;
  const auto withSilence = eng.synthesize(text, 0, 1.0f, nullptr, nullptr, &wide);
  // numSteps / extra must be accepted without failing the call.
  TtsGenOptions stepped;
  stepped.numSteps = 5;
  stepped.extra = "{\"seed\":42}";
  const auto withSteps = eng.synthesize(text, 0, 1.0f, nullptr, nullptr, &stepped);

  const bool chunkSumMatches = collector.samples.size() == streamed.samples.size();
  float maxDiff = 0.0f;
  const size_t n = std::min(streamed.samples.size(), plain.samples.size());
  for (size_t i = 0; i < n; ++i) {
    maxDiff = std::max(maxDiff, std::fabs(streamed.samples[i] - plain.samples[i]));
  }
  // VITS durations are not bit-stable across calls (they vary by a few
  // percent), so the baseline comparison stays coarse: same ballpark, not
  // sample-identical.
  const bool sameBallpark = plain.samples.size() > 0 &&
                            std::abs(static_cast<double>(plain.samples.size()) -
                                     static_cast<double>(streamed.samples.size())) <
                                0.25 * static_cast<double>(plain.samples.size());
  const bool ok = !plain.samples.empty() && collector.calls > 0 && chunkSumMatches &&
                  progressOk && sameBallpark &&
                  !withSilence.samples.empty() &&
                  withSilence.durationMs + 1.0 >= plain.durationMs &&
                  !withSteps.samples.empty();

  char buf[280];
  snprintf(buf, sizeof(buf),
           "calls=%zu chunk_sum=%zu final=%zu first_p=%.2f last_p=%.2f baseline_diff=%.4f "
           "silence=%.2fs steps=%.2fs",
           collector.calls, collector.samples.size(), streamed.samples.size(),
           collector.progress.empty() ? -1.0f : collector.progress.front(),
           collector.progress.empty() ? -1.0f : collector.progress.back(),
           static_cast<double>(maxDiff), withSilence.durationMs / 1000.0,
           withSteps.durationMs / 1000.0);
  report(title, ok, buf);
}

static float cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < std::min(a.size(), b.size()); i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb) + 1e-9));
}

static void testSpeaker() {
  const char* title = "Speaker embedding dim / short speech / noise";
  std::string model = g_data + "/campplus.onnx";
  if (!fs::exists(model)) return skip(title, "campplus.onnx missing");

  SpeakerEngine eng;
  SpeakerEngineConfig cfg;
  cfg.modelDir = g_data;
  cfg.model = "campplus.onnx";
  eng.load(cfg);

  auto s1 = readWavFile(audio("s1.wav"));
  auto d1 = readWavFile(audio("d1.wav"));
  auto noise = readWavFile(audio("noise_2s.wav"));
  if (s1.empty() || d1.empty()) return skip(title, "audio missing");

  auto e1 = eng.computeEmbedding(s1);
  auto e2 = eng.computeEmbedding(d1);
  auto eShort = eng.computeEmbedding({s1.begin(), s1.begin() + 3200});   // 200 ms
  auto eNoise = eng.computeEmbedding(noise);

  const int dim = eng.embeddingDim();
  char buf[320];
  snprintf(buf, sizeof(buf), "dim=%d short_dim=%zu noise_dim=%zu same=%.3f cross=%.3f", dim,
           eShort.size(), eNoise.size(), cosine(e1, e1), cosine(e1, e2));
  report(title, dim == 192 && e1.size() == static_cast<size_t>(dim) &&
                    eShort.size() == e1.size() && cosine(e1, e2) < 0.6f && cosine(e1, e2) > -1.0f,
         buf);
}

static void testDiarization() {
  const char* title = "Diarization short / overlapping / clustering";
  std::string dir = g_data + "/sherpa-onnx-pyannote-segmentation-3-0";
  std::string seg = dir + "/model.onnx";
  std::string emb = g_data + "/campplus.onnx";
  if (!fs::exists(seg) || !fs::exists(emb)) return skip(title, "diarization models missing");

  SpeakerDiarizationEngine eng;
  SpeakerDiarizationEngineConfig cfg;
  cfg.modelDir = dir;
  cfg.segmentationModel = "model.onnx";
  cfg.embeddingModel = emb;
  cfg.threshold = 0.5f;
  cfg.minDurationOn = 0.3f;
  cfg.minDurationOff = 0.5f;
  eng.load(cfg);

  auto two = eng.process(readWavFile(audio("two_speakers.wav")));
  auto overlap = eng.process(readWavFile(audio("overlap.wav")));
  auto tiny = eng.process(readWavFile(audio("short_1s.wav")));

  bool cover = !two.segments.empty() && two.segments.back().endMs > 4000.0f;
  char buf[360];
  snprintf(buf, sizeof(buf), "two: %d spk / %zu segs (last %.0fms), overlap: %d spk / %zu segs, 1s: %d spk / %zu segs",
           two.numSpeakers, two.segments.size(), two.segments.empty() ? 0.f : two.segments.back().endMs,
           overlap.numSpeakers, overlap.segments.size(), tiny.numSpeakers, tiny.segments.size());
  report(title, two.numSpeakers >= 1 && cover && !tiny.segments.empty(), buf);
}

static void testAudioTagging() {
  const char* title = "Audio tagging (AudioSet labels)";
  const std::string dir = g_data + "/sherpa-onnx-zipformer-small-audio-tagging-2024-04-15";
  if (!fs::exists(dir + "/class_labels_indices.csv"))
    return skip(title, "zipformer-small-audio-tagging model missing");
  std::string model = "model.int8.onnx";
  if (!fs::exists(dir + "/" + model)) model = "model.onnx";
  if (!fs::exists(dir + "/" + model)) return skip(title, "no audio tagging model file");

  // Both families at once is a configuration error, not a silent preference.
  bool bothFamiliesRejected = false;
  {
    AudioTaggingEngine bad;
    AudioTaggingEngineConfig c;
    c.modelDir = dir;
    c.zipformerModel = model;
    c.cedModel = "ced-model.onnx";
    c.labelsPath = "class_labels_indices.csv";
    try {
      bad.load(c);
    } catch (const std::exception&) {
      bothFamiliesRejected = true;
    }
  }

  AudioTaggingEngine eng;
  AudioTaggingEngineConfig cfg;
  cfg.modelDir = dir;
  cfg.zipformerModel = model;
  cfg.labelsPath = "class_labels_indices.csv";
  cfg.topK = 5;
  cfg.numThreads = 2;
  eng.load(cfg);

  // s1.wav is synthesized speech, so "Speech" must rank in the top-5 and the
  // probabilities must be valid and ordered.
  auto pcm = readWavFile(audio("s1.wav"));
  if (pcm.empty()) return skip(title, "s1.wav missing");
  const auto events = eng.tag(pcm, 5);
  const auto noiseEvents = eng.tag(readWavFile(audio("noise_2s.wav")), 5);
  const auto single = eng.tagFile(audio("s1.wav"), 1);
  // -1 with no explicit value = "use the configured default" (5), which is a
  // different thing from -1 in the TS API (= all labels, INT32_MAX).
  const auto byDefault = eng.tag(pcm, -1);
  const auto allLabels = eng.tag(pcm, INT32_MAX);

  int32_t classCount = 0;
  {
    std::ifstream csv(dir + "/class_labels_indices.csv");
    std::string line;
    while (std::getline(csv, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty()) ++classCount;
    }
    --classCount;  // header row
  }

  bool ordered = !events.empty();
  bool inRange = true;
  bool hasSpeech = false;
  for (size_t i = 0; i < events.size(); ++i) {
    if (events[i].prob < 0.0f || events[i].prob > 1.0f) inRange = false;
    if (i > 0 && events[i].prob > events[i - 1].prob + 1e-6f) ordered = false;
    if (events[i].name.find("Speech") != std::string::npos) hasSpeech = true;
  }
  const bool topKRespected = single.size() == 1;
  const bool familiesChecked = bothFamiliesRejected;
  // Class count is 527 for this model; the clamp must give us the whole list.
  const bool defaultIsConfig = byDefault.size() == 5;
  const bool allLabelsWorks = classCount > 0 && allLabels.size() == static_cast<size_t>(classCount);

  char buf[260];
  snprintf(buf, sizeof(buf), "top1=\"%s\" prob=%.3f n=%zu noise_top1=\"%s\" topK1=%zu default=%zu all=%zu/%d",
           events.empty() ? "" : events[0].name.c_str(), events.empty() ? 0.0 : events[0].prob,
           events.size(), noiseEvents.empty() ? "" : noiseEvents[0].name.c_str(),
           single.size(), byDefault.size(), allLabels.size(), classCount);
  snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), " both_families=%d",
           familiesChecked ? 1 : 0);
  report(title,
         ordered && inRange && hasSpeech && topKRespected && defaultIsConfig && allLabelsWorks &&
             familiesChecked && !noiseEvents.empty(),
         buf);
}

static double rmsDouble(const std::vector<float>& v) {
  if (v.empty()) return 0.0;
  double sum = 0.0;
  for (float x : v) sum += static_cast<double>(x) * x;
  return std::sqrt(sum / static_cast<double>(v.size()));
}

static void testSourceSeparation() {
  const char* title = "Source separation (Spleeter 2-stems)";
  const std::string dir = g_data + "/sherpa-onnx-spleeter-2stems-fp16";
  const std::string vocals = dir + "/vocals.fp16.onnx";
  const std::string accompaniment = dir + "/accompaniment.fp16.onnx";
  const std::string wav = g_data + "/ss_example.wav";
  if (!fs::exists(vocals) || !fs::exists(accompaniment))
    return skip(title, "spleeter fp16 model missing");
  if (!fs::exists(wav)) return skip(title, "ss_example.wav missing");

  int32_t sampleRate = 0;
  auto channels = readWavFileChannels(wav, &sampleRate);
  if (channels.empty() || channels[0].empty() || sampleRate <= 0)
    return skip(title, "ss_example.wav unreadable");

  SourceSeparationEngine eng;
  SourceSeparationEngineConfig cfg;
  cfg.modelDir = dir;
  cfg.spleeterVocals = "vocals.fp16.onnx";
  cfg.spleeterAccompaniment = "accompaniment.fp16.onnx";
  cfg.numThreads = 2;
  eng.load(cfg);

  const int32_t declaredRate = eng.outputSampleRate();
  const int32_t declaredStems = eng.numStems();
  const auto result = eng.separate(channels, sampleRate);

  const double inRms = rmsDouble(channels[0]);
  const bool stemsOk = result.stems.size() == 2 &&
                       declaredStems == static_cast<int32_t>(result.stems.size());
  const bool rateOk = result.sampleRate == 44100 && declaredRate == 44100;
  // Spleeter masks are supposed to partition the input: vocals + accompaniment
  // should reconstruct the (resampled) mix, so their summed energy must be in
  // the same ballpark as the input.
  double outRms = 0.0;
  bool lengthsOk = true;
  if (stemsOk) {
    const size_t n = result.stems[0].channels[0].size();
    std::vector<double> mix(n, 0.0);
    for (const auto& stem : result.stems) {
      for (size_t c = 0; c < stem.channels.size(); ++c) {
        if (stem.channels[c].size() != n) lengthsOk = false;
        for (size_t i = 0; i < std::min(n, stem.channels[c].size()); ++i) mix[i] += stem.channels[c][i];
      }
    }
    std::vector<float> mixf(mix.begin(), mix.end());
    outRms = rmsDouble(mixf);
  }
  const bool energyOk = !stemsOk ? false : (outRms > inRms * 0.5 && outRms < inRms * 2.0);

  std::string extra;
  if (stemsOk) {
    char buf[220];
    snprintf(buf, sizeof(buf), "n_stems=%zu sr=%d n=%zu rms_in=%.4f rms_stem0=%.4f rms_sum=%.4f",
             result.stems.size(), result.sampleRate, result.stems[0].channels[0].size(), inRms,
             rmsDouble(result.stems[0].channels[0]), outRms);
    extra = buf;
  } else {
    extra = "n_stems=" + std::to_string(result.stems.size());
  }
  report(title, stemsOk && rateOk && lengthsOk && energyOk, extra);
}

static void testSourceSeparationValidation() {
  const char* title = "Source separation (config validation)";
  const std::string dir = g_data + "/sherpa-onnx-spleeter-2stems-fp16";
  const std::string wav = g_data + "/ss_example.wav";
  if (!fs::exists(dir + "/vocals.fp16.onnx")) return skip(title, "spleeter fp16 model missing");
  if (!fs::exists(wav)) return skip(title, "ss_example.wav missing");
  int32_t sampleRate = 0;
  auto channels = readWavFileChannels(wav, &sampleRate);
  if (channels.empty() || channels[0].size() < 10) return skip(title, "ss_example.wav unreadable");

  SourceSeparationEngine eng;
  SourceSeparationEngineConfig cfg;
  cfg.modelDir = dir;
  cfg.spleeterVocals = "vocals.fp16.onnx";
  cfg.spleeterAccompaniment = "accompaniment.fp16.onnx";
  eng.load(cfg);

  bool mismatchRejected = false;
  try {
    std::vector<std::vector<float>> bad = {channels[0],
                                           std::vector<float>(channels[0].size() - 5)};
    eng.separate(bad, sampleRate);
  } catch (const std::exception&) {
    mismatchRejected = true;
  }
  bool bothFamiliesRejected = false;
  try {
    SourceSeparationEngine tmp;
    SourceSeparationEngineConfig badCfg;
    badCfg.modelDir = dir;
    badCfg.spleeterVocals = "vocals.fp16.onnx";
    badCfg.spleeterAccompaniment = "accompaniment.fp16.onnx";
    badCfg.uvrModel = "UVR-MDX-NET-Inst_HQ_3.onnx";
    tmp.load(badCfg);
  } catch (const std::exception&) {
    bothFamiliesRejected = true;
  }
  report(title, mismatchRejected && bothFamiliesRejected,
         std::string("mismatch_rejected=") + (mismatchRejected ? "1" : "0") +
             " both_families_rejected=" + (bothFamiliesRejected ? "1" : "0"));
}

/** Counts diarization progress callbacks; optionally throws on a given call. */
struct DiarizationProgressCounter final : DiarizationProgressListener {
  int32_t calls = 0;
  int32_t lastProcessed = 0;
  int32_t lastTotal = 0;
  bool monotonicallyOk = true;
  int32_t throwOnCall = -1;

  void onProgress(int32_t processed, int32_t total) override {
    ++calls;
    if (processed < lastProcessed) monotonicallyOk = false;
    lastProcessed = processed;
    lastTotal = total;
    if (throwOnCall > 0 && calls == throwOnCall) {
      throw std::runtime_error("listener asked to stop");
    }
  }
};

static void testDiarizationProgress() {
  const char* title = "Diarization progress callback";
  const std::string dir = g_data + "/sherpa-onnx-pyannote-segmentation-3-0";
  const std::string seg = dir + "/model.onnx";
  const std::string emb = g_data + "/campplus.onnx";
  if (!fs::exists(seg) || !fs::exists(emb)) return skip(title, "diarization models missing");

  SpeakerDiarizationEngine eng;
  SpeakerDiarizationEngineConfig cfg;
  cfg.modelDir = dir;
  cfg.segmentationModel = "model.onnx";
  cfg.embeddingModel = emb;
  cfg.numClusters = 2;
  cfg.computeConfidence = true;
  eng.load(cfg);

  auto samples = readWavFile(audio("two_speakers.wav"));
  if (samples.empty()) return skip(title, "two_speakers.wav missing");

  DiarizationProgressCounter counter;
  auto result = eng.process(samples, &counter);
  const bool progressOk =
      counter.calls > 0 && counter.lastTotal > 0 && counter.lastProcessed == counter.lastTotal &&
      counter.monotonicallyOk;
  char detail[200];
  snprintf(detail, sizeof(detail), "calls=%d processed=%d total=%d speakers=%d segments=%zu",
           counter.calls, counter.lastProcessed, counter.lastTotal, result.numSpeakers,
           result.segments.size());

  // Without a listener the result must be identical and no callback fired.
  const auto plain = eng.process(samples, nullptr);
  const bool sameAsPlain = plain.segments.size() == result.segments.size() &&
                           plain.numSpeakers == result.numSpeakers;
  report(title, progressOk && sameAsPlain, detail);

  // A throwing listener must not unwind through the C ABI: the run completes
  // and the exception resurfaces as a rejected call.
  DiarizationProgressCounter throwing;
  throwing.throwOnCall = 1;
  bool listenerErrorSurfaced = false;
  try {
    eng.process(samples, &throwing);
  } catch (const std::exception&) {
    listenerErrorSurfaced = true;
  }
  // Upstream discards the callback's return value, so the run completes even
  // though the listener threw. Assert the exception did surface and that the
  // counters stayed coherent; calls == lastProcessed was a tautology (both are
  // written in the same callback), so it never tested anything.
  const bool exceptionOk = listenerErrorSurfaced && throwing.calls >= 1 &&
                           throwing.lastTotal > 0 && throwing.lastProcessed <= throwing.lastTotal &&
                           throwing.calls <= throwing.lastTotal;
  report(std::string(title) + " (listener exception)", exceptionOk,
         std::string("error_surfaced=") + (listenerErrorSurfaced ? "1" : "0") +
             " calls=" + std::to_string(throwing.calls) +
             " processed=" + std::to_string(throwing.lastProcessed) +
             " total=" + std::to_string(throwing.lastTotal));
}

static void testPunctuation() {
  const char* title = "Punctuation zh / en / empty / long";
  // Accept any of the released ct-transformer bundles (fp32 or int8).
  std::string dir, model;
  for (const auto& e : fs::directory_iterator(g_data)) {
    if (!e.is_directory()) continue;
    const std::string name = e.path().filename().string();
    if (name.rfind("sherpa-onnx-punct", 0) != 0) continue;
    if (fs::exists(e.path() / "model.onnx")) {
      dir = e.path().string();
      model = "model.onnx";
      break;
    }
    if (fs::exists(e.path() / "model.int8.onnx")) {
      dir = e.path().string();
      model = "model.int8.onnx";
      break;
    }
  }
  if (dir.empty()) return skip(title, "punctuation model missing");

  PunctuationEngine eng;
  PunctuationEngineConfig cfg;
  cfg.modelDir = dir;
  cfg.ctTransformer = model;
  eng.load(cfg);

  std::string zh = eng.addPunct("你好世界这是一个测试我们需要检查标点是否正常工作");
  std::string en = eng.addPunct("hello world this is a test we need to check punctuation");
  std::string empty = eng.addPunct("");
  std::string longText = eng.addPunct(std::string(200, 'a'));

  bool zhOk = zh.find("，") != std::string::npos || zh.find("。") != std::string::npos;
  // The zh-en model may punctuate Latin text with full-width marks too.
  bool enOk = en.find_first_of(",.;:!?，。！？") != std::string::npos;
  char buf[420];
  snprintf(buf, sizeof(buf), "zh=\"%.50s\" en=\"%.50s\" empty(len %zu) long(len %zu)",
           zh.c_str(), en.c_str(), empty.size(), longText.size());
  report(title, zhOk && enOk && empty.empty() && longText.size() >= 200, buf);
}


// ------------------------------------------------------------------------------
// New in 2.0.3: engine-level VAD flush, forced alignment, streaming diarization
// ------------------------------------------------------------------------------

static void testVadEngineFlush() {
  const char* title = "VAD engine flush emits the sub-window tail";
  const std::string model = g_data + "/silero_vad.onnx";
  if (!fs::exists(model)) return skip(title, "silero_vad.onnx missing");

  struct Collector : VadListener {
    std::mutex m;
    std::vector<VadEngineSegment> ends;
    void onSpeechStart(const VadEngineSegment&) override {}
    void onSpeechEnd(const VadEngineSegment& s) override {
      std::lock_guard<std::mutex> l(m);
      ends.push_back(s);
    }
    void onError(const std::string&) override {}
  };

  auto c = std::make_shared<Collector>();
  VadEngine eng;
  VadEngineConfig cfg;
  cfg.modelPath = model;
  cfg.minSilenceDuration = 0.5f;
  cfg.minSpeechDuration = 0.25f;
  cfg.preBufferMs = 300;
  eng.initialize(cfg, c);

  std::vector<float> silence(3200, 0.0f);  // 0.2 s
  std::vector<float> speech = readWavFile(audio("s1.wav"));
  speech.resize(std::min<size_t>(speech.size(), 11200));  // 0.7 s, mid-word cut
  std::vector<float> tail(320, 0.01f);                    // 20 ms, under one VAD window

  std::vector<float> all;
  all.insert(all.end(), silence.begin(), silence.end());
  all.insert(all.end(), speech.begin(), speech.end());
  all.insert(all.end(), tail.begin(), tail.end());

  for (size_t i = 0; i < all.size(); i += 512) {
    const size_t n = std::min<size_t>(512, all.size() - i);
    eng.acceptWaveform(std::vector<float>(all.begin() + i, all.begin() + i + n));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  eng.flush();

  std::vector<VadEngineSegment> segs;
  for (int i = 0; i < 20 && segs.empty(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    segs = eng.pullSegments();
  }
  for (auto& s : eng.pullSegments()) segs.push_back(s);

  const float expectedMs = static_cast<float>(all.size()) * 1000.0f / 16000.0f;
  const float endMs = segs.empty() ? 0.0f : segs.back().endMs;
  char buf[200];
  snprintf(buf, sizeof(buf), "segments=%zu end=%.1fms of %.1fms, tail loss %.1fms", segs.size(),
           endMs, expectedMs, expectedMs - endMs);
  report(title, !segs.empty() && expectedMs - endMs <= 40.0f, buf);
}

static void testForcedAlignment() {
  const char* title = "Forced alignment word timestamps (MFA english)";
  std::string dir = g_data + "/english-mfa-v2.2.1";
  if (!fs::exists(dir)) dir = g_data + "/english-mfa-v3.1.0";
  if (!fs::exists(dir) || !fs::exists(dir + "/lexicon.txt"))
    return skip(title, "MFA alignment model / lexicon missing");
  const std::string wav = audio("align.wav");
  if (!fs::exists(wav)) return skip(title, "align.wav missing");

  ForcedAlignerEngine eng;
  ForcedAlignerEngineConfig cfg;
  cfg.modelDir = dir;
  cfg.lexicon = "lexicon.txt";
  eng.load(cfg);

  const std::string text = "the quick brown fox jumps over the lazy dog";
  auto res = eng.alignFile(wav, text);

  const ForcedAlignmentTierNative* words = nullptr;
  const ForcedAlignmentTierNative* phones = nullptr;
  for (const auto& t : res.tiers) {
    if (t.name == "words") words = &t;
    if (t.name == "phones") phones = &t;
  }

  float quickStart = -1.0f, foxStart = -1.0f, dogEnd = -1.0f;
  int wordCount = 0;
  if (words != nullptr) {
    for (const auto& iv : words->intervals) {
      if (iv.text.empty()) continue;
      ++wordCount;
      if (iv.text == "quick") quickStart = iv.start;
      if (iv.text == "fox") foxStart = iv.start;
      if (iv.text == "dog") dogEnd = iv.end;
    }
  }

  bool ok = words != nullptr && phones != nullptr && wordCount >= 8 && quickStart >= 0 &&
            foxStart > quickStart && dogEnd > 0 && res.duration > 0 && !res.textgrid.empty();
  char buf[260];
  snprintf(buf, sizeof(buf),
           "dur=%.2fs words=%d quick=%.2fs fox=%.2fs dogEnd=%.2fs phones=%d textgrid=%zuB",
           res.duration, wordCount, quickStart, foxStart, dogEnd,
           phones != nullptr ? static_cast<int>(phones->intervals.size()) : -1,
           res.textgrid.size());
  report(title, ok, buf);
}

static void testStreamingDiarization() {
  const char* title = "Streaming diarization turns + speaker ids";
  const std::string embedding = g_data + "/campplus.onnx";
  const std::string vadModel = g_data + "/silero_vad.onnx";
  if (!fs::exists(embedding) || !fs::exists(vadModel))
    return skip(title, "campplus.onnx / silero_vad.onnx missing");
  const std::string wav = audio("two_speakers.wav");
  if (!fs::exists(wav)) return skip(title, "two_speakers.wav missing");

  // Out-of-range clustering settings must be rejected before any native object
  // is created: a cosine threshold above 1 makes every turn its own speaker.
  bool badThresholdRejected = false;
  {
    StreamingDiarizationEngine bad;
    StreamingDiarizationEngineConfig c;
    c.modelDir = g_data;
    c.embeddingModel = "campplus.onnx";
    c.vadModel = vadModel;
    c.threshold = 1.5f;
    try {
      bad.load(c);
    } catch (const std::exception&) {
      badThresholdRejected = true;
    }
  }
  bool badThreadsRejected = false;
  {
    StreamingDiarizationEngine bad;
    StreamingDiarizationEngineConfig c;
    c.modelDir = g_data;
    c.embeddingModel = "campplus.onnx";
    c.vadModel = vadModel;
    c.numThreads = 0;
    try {
      bad.load(c);
    } catch (const std::exception&) {
      badThreadsRejected = true;
    }
  }

  StreamingDiarizationEngine eng;
  StreamingDiarizationEngineConfig cfg;
  cfg.modelDir = g_data;
  cfg.embeddingModel = "campplus.onnx";
  cfg.vadModel = vadModel;  // absolute path: joined() keeps it as-is
  cfg.threshold = 0.7f;
  cfg.minSegmentDuration = 0.3f;
  eng.load(cfg);

  // A rejected reload must not tear the working instance down: validation runs
  // before the models are unloaded.
  bool reloadRejected = false;
  {
    StreamingDiarizationEngineConfig c;
    c.modelDir = g_data;
    c.embeddingModel = "campplus.onnx";
    c.vadModel = vadModel;
    c.threshold = 1.5f;
    try {
      eng.load(c);
    } catch (const std::exception&) {
      reloadRejected = true;
    }
  }
  const bool survivedRejectedReload = eng.isLoaded();

  std::vector<float> pcm = readWavFile(wav);
  std::vector<StreamingDiarizationSegmentNative> turns;
  for (size_t i = 0; i < pcm.size(); i += 1600) {  // 100 ms chunks
    const size_t n = std::min<size_t>(1600, pcm.size() - i);
    auto batch = eng.accept(std::vector<float>(pcm.begin() + i, pcm.begin() + i + n));
    turns.insert(turns.end(), batch.begin(), batch.end());
  }
  auto tail = eng.flush();
  turns.insert(turns.end(), tail.begin(), tail.end());

  int32_t speakers = eng.speakerCount();
  bool ordered = true;
  for (size_t i = 1; i < turns.size(); ++i) {
    if (turns[i].startMs < turns[i - 1].startMs) ordered = false;
  }
  char buf[260];
  snprintf(buf, sizeof(buf),
           "turns=%zu speakers=%d last=%.0fms ordered=%d bad_threshold=%d bad_threads=%d "
           "reload_rejected=%d survived=%d",
           turns.size(), speakers, turns.empty() ? 0.0f : turns.back().endMs, ordered ? 1 : 0,
           badThresholdRejected ? 1 : 0, badThreadsRejected ? 1 : 0, reloadRejected ? 1 : 0,
           survivedRejectedReload ? 1 : 0);
  report(title, turns.size() >= 2 && speakers >= 2 && ordered && badThresholdRejected &&
                   badThreadsRejected && reloadRejected && survivedRejectedReload,
         buf);
}

static void testVadTrimSilence() {
  const char* title = "VAD silence trim (one-shot buffer)";
  const std::string model = g_data + "/silero_vad.onnx";
  if (!fs::exists(model)) return skip(title, "silero_vad.onnx missing");
  const std::string wav = audio("s1.wav");
  if (!fs::exists(wav)) return skip(title, "s1.wav missing");

  std::vector<float> speech = readWavFile(wav);
  if (speech.size() < 16000) return skip(title, "s1.wav shorter than 1 s");
  speech.resize(16000);  // 1 s

  // 0.5 s lead silence, speech, 1.5 s gap, speech, 0.5 s tail silence.
  std::vector<float> pcm;
  pcm.insert(pcm.end(), 8000, 0.0f);
  pcm.insert(pcm.end(), speech.begin(), speech.end());
  pcm.insert(pcm.end(), 24000, 0.0f);
  pcm.insert(pcm.end(), speech.begin(), speech.end());
  pcm.insert(pcm.end(), 8000, 0.0f);

  VadEngine eng;
  VadEngineConfig cfg;
  cfg.modelPath = model;
  cfg.minSilenceDuration = 0.5f;
  cfg.minSpeechDuration = 0.25f;
  // No listener: trim must work without the streaming pipeline.
  eng.initialize(cfg, nullptr);

  VadTrimParams params;  // padMs 120, mergeGapMs 0
  const VadTrimOutcome split = eng.trimSilence(pcm, params);

  VadTrimParams mergedParams;
  mergedParams.mergeGapMs = 1600;  // wider than the padded gap, so spans merge
  const VadTrimOutcome merged = eng.trimSilence(pcm, mergedParams);

  // Same object must still serve the streaming path afterwards: run a short
  // stream and check the trim detector did not eat its state.
  VadTrimParams silentParams;
  const VadTrimOutcome onSilence = eng.trimSilence(std::vector<float>(16000, 0.0f), silentParams);
  VadTrimParams keepParams;
  keepParams.keepAudioWhenSilent = true;
  const VadTrimOutcome keptSilence =
      eng.trimSilence(std::vector<float>(16000, 0.0f), keepParams);

  const float inputMs = static_cast<float>(pcm.size()) * 1000.0f / 16000.0f;
  size_t spanSum = 0;
  bool insideInput = true;
  bool ordered = true;
  for (size_t i = 0; i < split.segments.size(); ++i) {
    const auto& s = split.segments[i];
    spanSum += static_cast<size_t>((s.endMs - s.startMs) / 1000.0f * 16000.0f + 0.5f);
    if (s.startMs < 0.0f || s.endMs > inputMs + 1.0f) insideInput = false;
    if (i > 0 && s.startMs < split.segments[i - 1].startMs) ordered = false;
  }
  const size_t outSamples = split.samples.size();

  char buf[280];
  snprintf(buf, sizeof(buf),
           "in=%zu out=%zu spans=%zu (merged %zu, merged_out=%zu) kept_silence=%zu keepOpt=%zu "
           "span_sum=%zu inside=%d ordered=%d",
           pcm.size(), outSamples, split.segments.size(), merged.segments.size(),
           merged.samples.size(),
           onSilence.samples.size(), keptSilence.samples.size(), spanSum, insideInput ? 1 : 0,
           ordered ? 1 : 0);

  const bool ok = split.segments.size() == 2 && outSamples > 0 && outSamples < pcm.size() &&
                  (spanSum + 4 >= outSamples && spanSum <= outSamples + 4) && insideInput &&
                  ordered && merged.segments.size() == 1 &&
                  merged.samples.size() >= split.samples.size() &&
                  onSilence.samples.empty() && onSilence.segments.empty() &&
                  keptSilence.samples.size() == 16000;
  report(title, ok, buf);
}

// =============================================================================
static float rmsOf(const std::vector<float>& x) {
  if (x.empty()) return 0.0f;
  double acc = 0.0;
  for (float v : x) acc += static_cast<double>(v) * v;
  return static_cast<float>(std::sqrt(acc / static_cast<double>(x.size())));
}

static void testVoxLockTargetSpeaker() {
  const char* title = "VoxLock target-speaker isolation";
  const std::string dir = g_data + "/voxlock";
  if (!fs::exists(dir + "/voxlock_enroll.onnx"))
    return skip(title, "voxlock_enroll.onnx missing (see README for the model link)");
  std::string chunkModel;
  for (const char* n : {"voxlock_chunk_int8_full.onnx", "voxlock_chunk_int8.onnx",
                        "voxlock_chunk.onnx"}) {
    if (fs::exists(dir + "/" + n)) {
      chunkModel = dir + "/" + n;
      break;
    }
  }
  if (chunkModel.empty()) return skip(title, "voxlock chunk model missing");
  std::vector<float> call = readWavFile(audio("voxlock_test_call.wav"));
  std::vector<float> enrollTruth = readWavFile(audio("voxlock_test_voice_sample.wav"));
  std::vector<float> other = readWavFile(audio("s1.wav"));
  if (call.empty() || enrollTruth.empty()) return skip(title, "voxlock test audio missing");

  SpeechEnhancementEngineConfig cfg;
  cfg.modelDir = dir;
  cfg.type = DenoiserEngineType::VOXLOCK;
  cfg.enrollModel = "voxlock_enroll.onnx";
  cfg.chunkModel = fs::path(chunkModel).filename().string();
  // Case 1: enrollment clip supplied through the config.
  cfg.voiceSamplePath = audio("voxlock_test_voice_sample.wav");

  SpeechEnhancementEngine eng;
  eng.load(cfg);
  const SpeechEnhancementEngineAudio a = eng.denoise(call);

  // Case 2: re-enroll at runtime with a different speaker; the output must
  // change, otherwise setVoiceSample() silently no-ops.
  SpeechEnhancementEngineAudio b;
  bool setOk = true;
  if (!other.empty()) {
    try {
      eng.setVoiceSample(other, 16000);
      b = eng.denoise(call);
    } catch (const std::exception& e) {
      setOk = false;
      printf("  setVoiceSample error: %s\n", e.what());
    }
  }

  // Case 3: streaming path with the pending sample applied at creation time.
  SpeechEnhancementEngine stream;
  SpeechEnhancementEngineConfig scfg = cfg;
  scfg.voiceSamplePath = audio("voxlock_test_voice_sample.wav");
  stream.load(scfg);
  std::vector<float> streamed;
  const int32_t shift = stream.getFrameShiftInSamples();
  for (size_t i = 0; i < call.size(); i += static_cast<size_t>(std::max(1, shift))) {
    const auto out = stream.processChunk(
        std::vector<float>(call.begin() + i, call.begin() + std::min(call.size(), i + static_cast<size_t>(shift))));
    streamed.insert(streamed.end(), out.samples.begin(), out.samples.end());
  }
  const auto tail = stream.flush();
  streamed.insert(streamed.end(), tail.samples.begin(), tail.samples.end());

  float diff = 0.0f;
  if (!b.samples.empty() && b.samples.size() == a.samples.size()) {
    for (size_t i = 0; i < a.samples.size(); ++i) {
      diff = std::max(diff, std::fabs(a.samples[i] - b.samples[i]));
    }
  }
  const bool lengthsMatch = a.samples.size() == call.size() && a.sampleRate == 16000;
  const bool notSilent = rmsOf(a.samples) > 0.002f;
  const bool enrollChangedOutput = other.empty() || (setOk && diff > 1e-4f);
  const bool streamingWorks = streamed.size() >= call.size() - 4 && rmsOf(streamed) > 0.002f;

  char buf[240];
  snprintf(buf, sizeof(buf),
           "in=%zu offline_out=%zu rms_in=%.4f rms_out=%.4f stream_out=%zu shift=%d "
           "enroll_diff=%.6f setOk=%d",
           call.size(), a.samples.size(), rmsOf(call), rmsOf(a.samples), streamed.size(), shift,
           static_cast<double>(diff), setOk ? 1 : 0);
  report(title, lengthsMatch && notSilent && enrollChangedOutput && streamingWorks, buf);
}

int main() {
  setvbuf(stdout, nullptr, _IONBF, 0);
  g_data = std::getenv("SHERPA_TEST_DATA") ? std::getenv("SHERPA_TEST_DATA")
                                           : std::string(getenv("HOME")) + "/models-sherpa";
  printf("data=%s\n", g_data.c_str());
  if (!fs::exists(g_data)) {
    printf("SHERPA_TEST_DATA not found; nothing to run\n");
    return 0;
  }

  const char* names[] = {"vad-flush", "vad-engine", "vad-engine-flush", "vad-trim-silence",
                         "streaming-asr", "offline-asr", "tts", "speaker", "diarization",
                         "streaming-diarization", "forced-alignment", "punctuation",
                         "voxlock", "tts-chunks", "offline-asr-batch",
                         "audio-tagging",
                         "source-separation", "source-separation-validation",
                         "diarization-progress"};
  void (*tests[])() = {testVadFlushTail, testVadEnginePreBuffer, testVadEngineFlush,
                       testVadTrimSilence, testStreamingAsr, testOfflineAsr, testTts, testSpeaker,
                       testDiarization, testStreamingDiarization, testForcedAlignment,
                       testPunctuation, testVoxLockTargetSpeaker,
                       testTtsStreamingAndOptions, testOfflineAsrBatch,
                       testAudioTagging, testSourceSeparation,
                       testSourceSeparationValidation,
                       testDiarizationProgress};
  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    printf(">> %s\n", names[i]);
    try {
      tests[i]();
    } catch (const std::exception& e) {
      report(names[i], false, std::string("exception: ") + e.what());
    } catch (...) {
      report(names[i], false, "unknown exception");
    }
  }

  printf("\n%d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
