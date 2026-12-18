// ------------------------------------------------------------------------------
// test_core.cpp
// Unit tests for platform-agnostic helpers used by the native engines.
// These tests do not require a real sherpa-onnx model.
// ------------------------------------------------------------------------------
#include "AsrEngine.hpp"
#include "AudioFileReader.hpp"
#include "AudioUtils.hpp"
#include "ModelSingleton.hpp"
#include "SpeakerRecord.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace margelo::nitro::onnx::speech;

static void test_ms_to_samples() {
  assert(msToSamples(1000) == 16000);
  assert(msToSamples(300) == 4800);
  assert(msToSamples(0) == 0);
}

static void test_samples_to_ms() {
  assert(std::fabs(samplesToMs(16000) - 1000.0f) < 0.001f);
  assert(std::fabs(samplesToMs(4800) - 300.0f) < 0.001f);
}

static void test_float_byte_roundtrip() {
  std::vector<float> input = {0.0f, 0.5f, -0.5f, 1.0f, -1.0f};
  auto bytes = floatVectorToBytes(input);
  assert(bytes.size() == input.size() * sizeof(float));

  auto output = bytesToFloatVector(bytes.data(), bytes.size());
  assert(output.size() == input.size());
  for (size_t i = 0; i < input.size(); ++i) {
    assert(std::fabs(input[i] - output[i]) < 1e-6f);
  }
}

static void expect_near_vector(const std::vector<float>& a, const std::vector<float>& b) {
  assert(a.size() == b.size());
  for (size_t i = 0; i < a.size(); ++i) {
    assert(std::fabs(a[i] - b[i]) < 1e-6f);
  }
}

static void test_try_parse_speaker_index() {
  int32_t idx = -1;

  assert(tryParseSpeakerIndex("0", idx) && idx == 0);
  assert(tryParseSpeakerIndex("1", idx) && idx == 1);
  assert(tryParseSpeakerIndex("42", idx) && idx == 42);

  assert(!tryParseSpeakerIndex("", idx));
  assert(!tryParseSpeakerIndex("-1", idx));
  assert(!tryParseSpeakerIndex("+1", idx));
  assert(!tryParseSpeakerIndex("1.0", idx));
  assert(!tryParseSpeakerIndex("speaker-1", idx));
  assert(!tryParseSpeakerIndex("01x", idx));
  assert(!tryParseSpeakerIndex(" 1", idx));
  assert(!tryParseSpeakerIndex("12345678901", idx));  // longer than 10 digits
  assert(!tryParseSpeakerIndex("2147483648", idx));   // > INT32_MAX
}

static void test_speaker_record_roundtrip_embedding_only() {
  const char* path = "test_speaker_embedding_only.bin";
  const std::string id = "speaker-1";
  const std::string name = "Alice";
  const std::vector<float> embedding = {0.1f, -0.2f, 0.3f, 0.0f, 1.0f};

  writeSpeakerRecord(path, name, embedding, nullptr, 0);
  auto record = readSpeakerRecord(id, path);
  std::remove(path);

  assert(record.id == id);
  assert(record.name == name);
  assert(record.embeddingPath == path);
  expect_near_vector(record.embedding, embedding);
  assert(record.referenceAudio.empty());
  assert(record.referenceSampleRate == 0);
}

static void test_speaker_record_roundtrip_with_reference_audio() {
  const char* path = "test_speaker_with_ref.bin";
  const std::string id = "speaker-2";
  const std::string name = "Bob";
  const std::vector<float> embedding = {1.0f, 2.0f, 3.0f};
  const std::vector<float> reference = {0.0f, 0.25f, -0.5f, 0.75f, 1.0f};

  writeSpeakerRecord(path, name, embedding, &reference, 16000);
  auto record = readSpeakerRecord(id, path);
  std::remove(path);

  assert(record.id == id);
  assert(record.name == name);
  expect_near_vector(record.embedding, embedding);
  expect_near_vector(record.referenceAudio, reference);
  assert(record.referenceSampleRate == 16000);
}

static void test_speaker_record_rejects_bad_magic() {
  const char* path = "test_speaker_bad_magic.bin";
  {
    FILE* f = fopen(path, "wb");
    assert(f != nullptr);
    fwrite("XXXX", 1, 4, f);
    fclose(f);
  }
  bool threw = false;
  try {
    readSpeakerRecord("x", path);
  } catch (const std::exception&) {
    threw = true;
  }
  std::remove(path);
  assert(threw);
}

static void test_is_wav_file_sniffs_magic() {
  // Name is irrelevant: the sniffer looks at RIFF/WAVE, so a PCM16 file called
  // ".WAV" (or a WAV with no extension) is not mistaken for raw float32 PCM.
  const std::string wavPath = "test_is_wav.UPPER.WAV";
  {
    FILE* f = fopen(wavPath.c_str(), "wb");
    assert(f != nullptr);
    fwrite("RIFF____WAVE", 1, 12, f);
    fclose(f);
  }
  assert(isWavFile(wavPath));

  const std::string rawPath = "test_not_wav.pcm";
  {
    FILE* f = fopen(rawPath.c_str(), "wb");
    assert(f != nullptr);
    fwrite("RIFF____AVI ", 1, 12, f);
    fclose(f);
  }
  assert(!isWavFile(rawPath));
  assert(!isWavFile("test_does_not_exist.wav"));

  // RF64 is >4 GB WAV: routed to the WAV reader (so it errors clearly) rather
  // than being decoded as raw f32 PCM.
  const std::string rf64Path = "test_rf64.wav";
  {
    FILE* f = fopen(rf64Path.c_str(), "wb");
    assert(f != nullptr);
    fwrite("RF64____WAVE", 1, 12, f);
    // Pad to the 44-byte minimum the reader insists on before parsing chunks.
    for (int i = 0; i < 32; ++i) fputc(0, f);
    fclose(f);
  }
  assert(isWavFile(rf64Path));
  bool rf64Threw = false;
  try {
    readWavFile(rf64Path);
  } catch (const std::exception&) {
    rf64Threw = true;
  }
  std::remove(rf64Path.c_str());
  assert(rf64Threw);

  // A 5 GiB sparse RF64 must be rejected from the header alone: allocating the
  // payload first would either OOM or take seconds.
  const std::string bigPath = "test_rf64_big.wav";
  {
    FILE* f = fopen(bigPath.c_str(), "wb");
    assert(f != nullptr);
    fwrite("RF64____WAVE", 1, 12, f);
    fclose(f);
    assert(truncate(bigPath.c_str(), static_cast<off_t>(5) << 30) == 0);
  }
  const auto t0 = std::chrono::steady_clock::now();
  bool bigThrew = false;
  try {
    readWavFile(bigPath);
  } catch (const std::exception&) {
    bigThrew = true;
  }
  const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0).count();
  std::remove(bigPath.c_str());
  assert(bigThrew);
  assert(elapsedMs < 200);

  std::remove(wavPath.c_str());
  std::remove(rawPath.c_str());
}

static void writePcm16Wav(const std::string& path, uint16_t channels, uint32_t rate,
                          const std::vector<int16_t>& interleaved) {
  FILE* f = fopen(path.c_str(), "wb");
  assert(f != nullptr);
  const uint32_t dataBytes = static_cast<uint32_t>(interleaved.size() * sizeof(int16_t));
  const uint16_t blockAlign = static_cast<uint16_t>(channels * sizeof(int16_t));
  const uint32_t byteRate = rate * blockAlign;
  fwrite("RIFF", 1, 4, f);
  const uint32_t riffSize = 36 + dataBytes;
  fwrite(&riffSize, 4, 1, f);
  fwrite("WAVE", 1, 4, f);
  fwrite("fmt ", 1, 4, f);
  const uint32_t fmtSize = 16;
  fwrite(&fmtSize, 4, 1, f);
  const uint16_t format = 1;
  fwrite(&format, 2, 1, f);
  fwrite(&channels, 2, 1, f);
  fwrite(&rate, 4, 1, f);
  fwrite(&byteRate, 4, 1, f);
  fwrite(&blockAlign, 2, 1, f);
  const uint16_t bits = 16;
  fwrite(&bits, 2, 1, f);
  fwrite("data", 1, 4, f);
  fwrite(&dataBytes, 4, 1, f);
  if (!interleaved.empty()) fwrite(interleaved.data(), sizeof(int16_t), interleaved.size(), f);
  fclose(f);
}

/** The in-memory algorithm, kept as an oracle for the block-driven reader. */
static std::vector<float> referenceMono16k(const std::vector<float>& mono, uint32_t rate) {
  if (rate == 16000) return mono;
  const double ratio = static_cast<double>(rate) / 16000.0;
  const size_t outSize = static_cast<size_t>(std::ceil(mono.size() / ratio));
  std::vector<float> out(outSize);
  for (size_t i = 0; i < outSize; ++i) {
    const double srcPos = static_cast<double>(i) * ratio;
    const size_t idx = static_cast<size_t>(srcPos);
    const double frac = srcPos - static_cast<double>(idx);
    out[i] = idx + 1 < mono.size()
                 ? static_cast<float>(mono[idx] * (1.0 - frac) + mono[idx + 1] * frac)
                 : mono[idx];
  }
  return out;
}

static void test_wav_reads_16k_mono_across_blocks() {
  // 20000 frames crosses the reader's 8192-frame block boundary twice; a ramp
  // catches a seam, a dropped frame or an off-by-one in the block stitching.
  const std::string path = "test_wav_blocks.wav";
  const size_t frames = 20000;
  std::vector<int16_t> pcm(frames);
  for (size_t i = 0; i < frames; ++i) {
    pcm[i] = static_cast<int16_t>(static_cast<int>(i % 2000) - 1000);
  }
  writePcm16Wav(path, 1, 16000, pcm);

  const auto out = readWavFile(path);
  std::remove(path.c_str());
  assert(out.size() == frames);
  for (size_t i = 0; i < frames; ++i) {
    assert(std::fabs(out[i] - static_cast<float>(pcm[i]) / 32768.0f) < 1e-7f);
  }
}

static void test_wav_downmix_and_resample_match_reference() {
  // Stereo 44.1 kHz across several blocks, downmixed and resampled: the result
  // must equal the in-memory algorithm sample for sample.
  const std::string path = "test_wav_44k.wav";
  const size_t frames = 20000;
  std::vector<int16_t> pcm(frames * 2);
  std::vector<float> mono(frames);
  for (size_t i = 0; i < frames; ++i) {
    const int16_t left = static_cast<int16_t>((static_cast<int>(i) * 7) % 1000 - 500);
    const int16_t right = static_cast<int16_t>((static_cast<int>(i) * 11) % 1000 - 500);
    pcm[i * 2] = left;
    pcm[i * 2 + 1] = right;
    mono[i] = (static_cast<float>(left) / 32768.0f + static_cast<float>(right) / 32768.0f) * 0.5f;
  }
  writePcm16Wav(path, 2, 44100, pcm);

  const auto out = readWavFile(path);
  std::remove(path.c_str());
  const auto expected = referenceMono16k(mono, 44100);
  assert(out.size() == expected.size());
  for (size_t i = 0; i < out.size(); ++i) {
    assert(std::fabs(out[i] - expected[i]) < 1e-6f);
  }
}

static void test_audio_read_limits_are_configurable() {
  // A two-second file: accepted by default, rejected when the caller tightens
  // the duration cap, and accepted again when the cap is disabled.
  const std::string path = "test_wav_limits.wav";
  const size_t frames = 32000;
  writePcm16Wav(path, 1, 16000, std::vector<int16_t>(frames, 0));

  ReadLimits limits;
  limits.maxDurationSeconds = 1.0;
  bool threw = false;
  try {
    readWavFile(path, limits);
  } catch (const std::exception& e) {
    threw = std::string(e.what()).find("too long") != std::string::npos;
  }
  assert(threw);
  assert(readWavFile(path).size() == frames);

  ReadLimits unlimited;
  unlimited.maxDurationSeconds = 0.0;  // non-positive disables the cap
  assert(readWavFile(path, unlimited).size() == frames);
  std::remove(path.c_str());

  // Raw PCM honours the byte cap instead, since it declares no duration.
  const std::string pcmPath = "test_raw_limits.pcm";
  {
    FILE* f = fopen(pcmPath.c_str(), "wb");
    assert(f != nullptr);
    const std::vector<float> samples(frames, 0.0f);
    fwrite(samples.data(), sizeof(float), samples.size(), f);
    fclose(f);
  }
  ReadLimits byteLimited;
  byteLimited.maxFileBytes = 4 * 1000;
  threw = false;
  try {
    readRawPcmFile(pcmPath, byteLimited);
  } catch (const std::exception& e) {
    threw = std::string(e.what()).find("too large") != std::string::npos;
  }
  assert(threw);
  assert(readRawPcmFile(pcmPath).size() == frames);
  std::remove(pcmPath.c_str());
}

static void test_wav_resample_rate_matrix_matches_reference() {
  // 8 kHz exercises upsampling (several output samples between two frames, and
  // the block boundary needs the previous block's last frame); 48 kHz is the
  // common downsampling case. Both are compared against the in-memory oracle.
  const size_t frames = 20000;
  for (uint32_t rate : {8000u, 22050u, 48000u}) {
    std::vector<int16_t> pcm(frames);
    std::vector<float> mono(frames);
    for (size_t i = 0; i < frames; ++i) {
      const int16_t value = static_cast<int16_t>((static_cast<int>(i) * 13) % 2000 - 1000);
      pcm[i] = value;
      mono[i] = static_cast<float>(value) / 32768.0f;
    }
    const std::string path = "test_wav_rate_" + std::to_string(rate) + ".wav";
    writePcm16Wav(path, 1, rate, pcm);

    const auto out = readWavFile(path);
    std::remove(path.c_str());
    const auto expected = referenceMono16k(mono, rate);
    assert(out.size() == expected.size());
    for (size_t i = 0; i < out.size(); ++i) {
      assert(std::fabs(out[i] - expected[i]) < 1e-6f);
    }
  }
}

static void test_wav_oversized_fmt_chunk_is_not_allocated() {
  // A crafted header can declare a ~4 GiB `fmt ` chunk. Only the 16 base bytes
  // are parsed, so this must fail as "missing data", quickly and without an
  // allocation sized by the declared length.
  const std::string path = "test_wav_big_fmt.wav";
  {
    FILE* f = fopen(path.c_str(), "wb");
    assert(f != nullptr);
    fwrite("RIFF", 1, 4, f);
    const uint32_t riffSize = 0xFFFFFFFFu;
    fwrite(&riffSize, 4, 1, f);
    fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    const uint32_t fmtSize = 0x7FFFFFF0u;
    fwrite(&fmtSize, 4, 1, f);
    const uint16_t format = 1, channels = 1, bits = 16, blockAlign = 2;
    const uint32_t rate = 16000, byteRate = 32000;
    fwrite(&format, 2, 1, f);
    fwrite(&channels, 2, 1, f);
    fwrite(&rate, 4, 1, f);
    fwrite(&byteRate, 4, 1, f);
    fwrite(&blockAlign, 2, 1, f);
    fwrite(&bits, 2, 1, f);
    fclose(f);
    // Sparse file: the declared fmt length exists on disk, but nothing is data.
    assert(truncate(path.c_str(), static_cast<off_t>(300) << 20) == 0);
  }
  const auto t0 = std::chrono::steady_clock::now();
  bool threw = false;
  std::string message;
  try {
    readWavFile(path);
  } catch (const std::exception& e) {
    threw = true;
    message = e.what();
  }
  const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0).count();
  std::remove(path.c_str());
  assert(threw);
  assert(message.find("missing") != std::string::npos);
  assert(elapsedMs < 200);
}

static void test_wav_duration_cap_rejects_huge_riff() {
  // A sparse RIFF declaring ~300 MB of data is legal; the reader must reject it
  // from the declared length (decoded samples exceed the cap) instead of
  // streaming 300 MB, and it must do so without a large allocation.
  const std::string path = "test_riff_too_long.wav";
  {
    FILE* f = fopen(path.c_str(), "wb");
    assert(f != nullptr);
    fwrite("RIFF", 1, 4, f);
    const uint32_t riffSize = 0xFFFFFFFFu;
    fwrite(&riffSize, 4, 1, f);
    fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    const uint32_t fmtSize = 16;
    fwrite(&fmtSize, 4, 1, f);
    const uint16_t format = 1, channels = 1, bits = 16, blockAlign = 2;
    const uint32_t rate = 16000, byteRate = 32000;
    fwrite(&format, 2, 1, f);
    fwrite(&channels, 2, 1, f);
    fwrite(&rate, 4, 1, f);
    fwrite(&byteRate, 4, 1, f);
    fwrite(&blockAlign, 2, 1, f);
    fwrite(&bits, 2, 1, f);
    fwrite("data", 1, 4, f);
    const uint32_t dataSize = 0xFFFFFFFFu;
    fwrite(&dataSize, 4, 1, f);
    fclose(f);
    assert(truncate(path.c_str(), static_cast<off_t>(300) << 20) == 0);
  }
  const auto t0 = std::chrono::steady_clock::now();
  bool threw = false;
  std::string message;
  try {
    readWavFile(path);
  } catch (const std::exception& e) {
    threw = true;
    message = e.what();
  }
  const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                             std::chrono::steady_clock::now() - t0).count();
  std::remove(path.c_str());
  assert(threw);
  assert(message.find("too long") != std::string::npos);
  assert(elapsedMs < 200);
}

static void test_model_singleton_dedups_creation() {
  ModelSingleton<int> cache;
  std::atomic<int> calls{0};
  std::vector<std::shared_ptr<int>> got(4);
  std::vector<std::thread> threads;
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&cache, &calls, &got, i] {
      got[static_cast<size_t>(i)] = cache.getOrCreate("shared", [&calls](const std::string&) {
        calls.fetch_add(1);
        // Long enough that the other three callers are certainly waiting.
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        return std::make_shared<int>(42);
      });
    });
  }
  for (auto& t : threads) t.join();
  assert(calls.load() == 1);
  for (const auto& p : got) assert(p != nullptr && p.get() == got[0].get());
}

static void test_model_singleton_does_not_block_other_keys() {
  ModelSingleton<int> cache;
  std::promise<void> release;
  auto released = release.get_future().share();
  std::atomic<bool> inFactory{false};
  std::thread slow([&cache, &inFactory, released] {
    cache.getOrCreate("slow", [&inFactory, released](const std::string&) {
      inFactory = true;
      released.wait();
      return std::make_shared<int>(1);
    });
  });
  while (!inFactory.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));

  // The slow factory is still running; a different key must be served meanwhile.
  auto fast = cache.getOrCreate("fast", [](const std::string&) { return std::make_shared<int>(2); });
  assert(fast != nullptr && *fast == 2);

  release.set_value();
  slow.join();
}

static void test_qnn_artifact_extension_classification() {
  using Kind = margelo::nitro::onnx::speech::QnnArtifactKind;
  assert(margelo::nitro::onnx::speech::classifyQnnArtifactByExtension("encoder.onnx") == Kind::Onnx);
  assert(margelo::nitro::onnx::speech::classifyQnnArtifactByExtension("encoder.ONNX") == Kind::Onnx);
  assert(margelo::nitro::onnx::speech::classifyQnnArtifactByExtension("decoder.bin") == Kind::ContextBin);
  assert(margelo::nitro::onnx::speech::classifyQnnArtifactByExtension("decoder.BIN") == Kind::ContextBin);
  assert(margelo::nitro::onnx::speech::classifyQnnArtifactByExtension("joiner.so") == Kind::ModelSo);
  assert(margelo::nitro::onnx::speech::classifyQnnArtifactByExtension("joiner.SO") == Kind::ModelSo);
  assert(margelo::nitro::onnx::speech::classifyQnnArtifactByExtension("model") == Kind::Unknown);
}

static void test_qnn_artifact_slots() {
  AsrEngineConfig cfg;
  cfg.encoder = "encoder";
  cfg.decoder = "decoder";
  cfg.joiner = "joiner";
  cfg.model = "model";
  cfg.whisperEncoder = "wenc";
  cfg.whisperDecoder = "wdec";

  const auto eq = [](const std::vector<std::string>& got,
                     std::initializer_list<const char*> want) {
    if (got.size() != want.size()) return false;
    for (size_t i = 0; i < got.size(); ++i) {
      if (got[i] != want.begin()[i]) return false;
    }
    return true;
  };

  // Streaming zipformer assembles the transducer encoder/decoder/joiner slots;
  // the single `model` slot must not be the one the router inspects.
  cfg.type = AsrModelType::ZIPFORMER;
  assert(eq(qnnArtifactSlots(cfg, true), {"encoder", "decoder", "joiner"}));

  // Offline zipformer-ctc carries the single model slot.
  assert(eq(qnnArtifactSlots(cfg, false), {"model"}));

  // Offline Moonshine keeps the preprocessor next to encoder/decoder/joiner;
  // an empty joiner (merged decoder) is omitted.
  cfg.type = AsrModelType::MOONSHINE;
  cfg.joiner = "";
  assert(eq(qnnArtifactSlots(cfg, false), {"model", "encoder", "decoder"}));
  cfg.joiner = "cached";
  assert(eq(qnnArtifactSlots(cfg, false), {"model", "encoder", "decoder", "cached"}));

  cfg.type = AsrModelType::WHISPER;
  assert(eq(qnnArtifactSlots(cfg, false), {"wenc", "wdec"}));
}

static void test_qnn_uniform_routing_decision() {
  using Kind = margelo::nitro::onnx::speech::QnnArtifactKind;
  using margelo::nitro::onnx::speech::classifyUniformQnnArtifact;

  // Full .onnx transducer/CTC slots: not a native artifact, EP candidate.
  bool mixed = false;
  Kind kind = classifyUniformQnnArtifact(
      {"encoder.onnx", "decoder.onnx", "joiner.onnx"}, mixed);
  assert(kind == Kind::Onnx && !mixed);

  // Full context binaries: native QNN backend.
  kind = classifyUniformQnnArtifact({"encoder.bin", "decoder.bin", "joiner.bin"}, mixed);
  assert(kind == Kind::ContextBin && !mixed);

  // Full model shared libraries: native QNN backend.
  kind = classifyUniformQnnArtifact({"encoder.so", "decoder.so", "joiner.so"}, mixed);
  assert(kind == Kind::ModelSo && !mixed);

  // Free model slots among .onnx do not flip the routing to native or mixed.
  kind = classifyUniformQnnArtifact({"encoder.onnx", "", "joiner.onnx", "", ""}, mixed);
  assert(kind == Kind::Onnx && !mixed);

  // One .onnx and one .bin disagree: rejected, not guessed.
  kind = classifyUniformQnnArtifact({"encoder.onnx", "decoder.bin", "joiner.onnx"}, mixed);
  assert(mixed);

  // A non-empty unknown extension is neither native nor a recognized artifact.
  kind = classifyUniformQnnArtifact({"model"}, mixed);
  assert(kind == Kind::Unknown && !mixed);

  // An entirely empty slot list carries no artifact.
  kind = classifyUniformQnnArtifact({"", "", ""}, mixed);
  assert(kind == Kind::Unknown && !mixed);
}

static void test_model_singleton_propagates_creation_failure() {
  ModelSingleton<int> cache;
  std::atomic<int> calls{0};
  std::atomic<int> failures{0};
  auto factory = [&calls](const std::string&) -> std::shared_ptr<int> {
    calls.fetch_add(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    throw std::runtime_error("boom");
  };
  auto worker = [&cache, &factory, &failures] {
    try {
      cache.getOrCreate("failing", factory);
    } catch (const std::exception&) {
      failures.fetch_add(1);
    }
  };
  std::thread a(worker);
  std::thread b(worker);
  a.join();
  b.join();

  // Both callers share one attempt and both observe the failure.
  assert(calls.load() == 1);
  assert(failures.load() == 2);

  // A failed load is not cached: the next call retries from scratch.
  bool threw = false;
  try {
    cache.getOrCreate("failing", factory);
  } catch (const std::exception&) {
    threw = true;
  }
  assert(threw);
  assert(calls.load() == 2);
}

int main() {
  test_ms_to_samples();
  test_samples_to_ms();
  test_float_byte_roundtrip();
  test_try_parse_speaker_index();
  test_speaker_record_roundtrip_embedding_only();
  test_speaker_record_roundtrip_with_reference_audio();
  test_speaker_record_rejects_bad_magic();
  test_is_wav_file_sniffs_magic();
  test_wav_reads_16k_mono_across_blocks();
  test_wav_downmix_and_resample_match_reference();
  test_wav_resample_rate_matrix_matches_reference();
  test_wav_oversized_fmt_chunk_is_not_allocated();
  test_wav_duration_cap_rejects_huge_riff();
  test_audio_read_limits_are_configurable();
  test_model_singleton_dedups_creation();
  test_model_singleton_does_not_block_other_keys();
  test_qnn_artifact_extension_classification();
  test_qnn_artifact_slots();
  test_qnn_uniform_routing_decision();
  test_model_singleton_propagates_creation_failure();
  return 0;
}
