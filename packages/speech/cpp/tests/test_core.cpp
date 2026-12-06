// ------------------------------------------------------------------------------
// test_core.cpp
// Unit tests for platform-agnostic helpers used by the native engines.
// These tests do not require a real sherpa-onnx model.
// ------------------------------------------------------------------------------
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

static void test_wav_rejects_oversized_riff() {
  // Classic RIFF can legally describe ~4 GB, but the reader holds the whole file
  // in memory before parsing chunks, so the byte cap must reject it from the
  // header alone instead of attempting the allocation.
  const std::string path = "test_riff_too_large.wav";
  {
    FILE* f = fopen(path.c_str(), "wb");
    assert(f != nullptr);
    fwrite("RIFF____WAVE", 1, 12, f);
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
  assert(message.find("too large") != std::string::npos);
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
  test_wav_rejects_oversized_riff();
  test_model_singleton_dedups_creation();
  test_model_singleton_does_not_block_other_keys();
  test_model_singleton_propagates_creation_failure();
  return 0;
}
