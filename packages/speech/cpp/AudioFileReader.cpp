// ------------------------------------------------------------------------------
// AudioFileReader.cpp
// ------------------------------------------------------------------------------
#include "AudioFileReader.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace margelo::nitro::onnx::speech {

namespace {

static_assert(std::endian::native == std::endian::little,
              "WAV reader assumes little-endian targets");

constexpr int32_t kTargetSampleRate = 16000;
// The reader holds the whole file in memory before decoding. A 4 GB RIFF file
// (the classic container limit) would already be a bad_alloc on a phone, and the
// allocation happens before any chunk is parsed, so cap it at a length speech
// input never legitimately reaches (~30 min of 44.1 kHz stereo 16-bit).
constexpr std::size_t kMaxWavBytes = 256u * 1024u * 1024u;

struct WavHeader {
  uint16_t audioFormat = 0;
  uint16_t numChannels = 0;
  uint32_t sampleRate = 0;
  uint16_t bitsPerSample = 0;
};

WavHeader parseFmtChunk(const uint8_t* data, size_t size) {
  if (size < 16) {
    throw std::runtime_error("WAV fmt chunk too small");
  }
  WavHeader h;
  std::memcpy(&h.audioFormat, data, 2);
  std::memcpy(&h.numChannels, data + 2, 2);
  std::memcpy(&h.sampleRate, data + 4, 4);
  // fmt chunk layout: format(0) channels(2) sampleRate(4) byteRate(8)
  // blockAlign(12) bitsPerSample(14). Reading +12 yields blockAlign, which for
  // 16-bit mono is 2 and for 16-bit stereo is 4 - decoding with that value
  // either throws or reinterprets int16 samples as int32.
  std::memcpy(&h.bitsPerSample, data + 14, 2);

  if (h.audioFormat != 1 && h.audioFormat != 3) {
    throw std::runtime_error("Unsupported WAV audio format (only PCM=1 and IEEE float=3 supported)");
  }
  if (h.numChannels == 0 || h.sampleRate == 0 || h.bitsPerSample == 0) {
    throw std::runtime_error("Invalid WAV header: zero channels, sample rate, or bits per sample");
  }
  return h;
}

std::vector<float> decodeSamples(const uint8_t* data, size_t byteCount, uint16_t audioFormat, uint16_t bitsPerSample) {
  if (audioFormat == 1 && bitsPerSample == 16) {
    const size_t sampleCount = byteCount / 2;
    std::vector<float> out(sampleCount);
    const auto* raw = reinterpret_cast<const int16_t*>(data);
    constexpr float scale = 1.0f / 32768.0f;
    for (size_t i = 0; i < sampleCount; ++i) {
      out[i] = static_cast<float>(raw[i]) * scale;
    }
    return out;
  }
  if (audioFormat == 1 && bitsPerSample == 32) {
    const size_t sampleCount = byteCount / 4;
    std::vector<float> out(sampleCount);
    const auto* raw = reinterpret_cast<const int32_t*>(data);
    constexpr float scale = 1.0f / 2147483648.0f;
    for (size_t i = 0; i < sampleCount; ++i) {
      out[i] = static_cast<float>(raw[i]) * scale;
    }
    return out;
  }
  if (audioFormat == 3 && bitsPerSample == 32) {
    const size_t sampleCount = byteCount / 4;
    std::vector<float> out(sampleCount);
    std::memcpy(out.data(), data, sampleCount * sizeof(float));
    return out;
  }
  throw std::runtime_error("Unsupported WAV sample format: format=" +
                           std::to_string(audioFormat) + " bits=" + std::to_string(bitsPerSample));
}

std::vector<float> toMono(const std::vector<float>& samples, uint16_t channels) {
  if (channels == 1) return samples;
  const size_t frames = samples.size() / channels;
  std::vector<float> out(frames);
  const float inv = 1.0f / static_cast<float>(channels);
  for (size_t i = 0; i < frames; ++i) {
    float sum = 0.0f;
    for (uint16_t c = 0; c < channels; ++c) {
      sum += samples[i * channels + c];
    }
    out[i] = sum * inv;
  }
  return out;
}

std::vector<float> resample(const std::vector<float>& samples, uint32_t fromRate, uint32_t toRate) {
  if (fromRate == toRate || samples.empty()) return samples;
  const double ratio = static_cast<double>(fromRate) / static_cast<double>(toRate);
  const size_t outSize = static_cast<size_t>(std::ceil(samples.size() / ratio));
  std::vector<float> out(outSize);
  for (size_t i = 0; i < outSize; ++i) {
    const double srcPos = static_cast<double>(i) * ratio;
    const size_t idx = static_cast<size_t>(srcPos);
    const double frac = srcPos - static_cast<double>(idx);
    if (idx + 1 < samples.size()) {
      out[i] = static_cast<float>(samples[idx] * (1.0 - frac) + samples[idx + 1] * frac);
    } else {
      out[i] = samples[idx];
    }
  }
  return out;
}

}  // namespace

namespace {

struct WavPayload {
  std::vector<float> samples;  // interleaved
  WavHeader header;
};

WavPayload readWavPayload(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Cannot open WAV file: " + path);
  }

  file.seekg(0, std::ios::end);
  const auto fileSize = file.tellg();
  file.seekg(0, std::ios::beg);

  if (fileSize < 44) {
    throw std::runtime_error("File too small to be a valid WAV: " + path);
  }
  if (static_cast<std::size_t>(fileSize) > kMaxWavBytes) {
    throw std::runtime_error("WAV file too large (max " + std::to_string(kMaxWavBytes) +
                             " bytes, got " + std::to_string(static_cast<long long>(fileSize)) +
                             "): " + path);
  }

  // Validate the 12-byte container header before allocating the payload: RF64
  // exists precisely for files above 4 GB, so reading it into memory first only
  // to reject it would defeat the check (and can fail as a bad_alloc instead).
  char magic[12] = {};
  file.read(magic, sizeof(magic));
  if (file.gcount() != static_cast<std::streamsize>(sizeof(magic))) {
    throw std::runtime_error("Invalid WAV header: " + path);
  }
  if (std::memcmp(magic, "RF64", 4) == 0 && std::memcmp(magic + 8, "WAVE", 4) == 0) {
    // RF64 describes its data chunk through a ds64 chunk instead of a 32-bit
    // size, so the chunk walk below would misread it.
    throw std::runtime_error(
        "RF64 WAV files are not supported; convert to classic RIFF/WAVE or raw PCM: " + path);
  }
  if (std::memcmp(magic, "RIFF", 4) != 0 || std::memcmp(magic + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("Not a valid WAV file: " + path);
  }

  std::vector<uint8_t> buf(static_cast<size_t>(fileSize));
  file.clear();
  file.seekg(0, std::ios::beg);
  file.read(reinterpret_cast<char*>(buf.data()), fileSize);
  if (file.gcount() != static_cast<std::streamsize>(fileSize)) {
    // The header promised more bytes than the file holds (truncated copy, flaky
    // storage): fail here rather than parse a half-filled buffer.
    throw std::runtime_error("Failed to read WAV payload: " + path);
  }

  const uint8_t* dataChunk = nullptr;
  size_t dataChunkSize = 0;
  std::optional<WavHeader> header;

  size_t pos = 12;
  while (pos + 8 <= buf.size()) {
    const char* chunkId = reinterpret_cast<const char*>(buf.data() + pos);
    uint32_t chunkSize = 0;
    std::memcpy(&chunkSize, buf.data() + pos + 4, 4);

    // A truncated or hand-crafted file can declare a chunk larger than the
    // bytes that actually exist; clamp so the cursor stays inside the buffer
    // and decodeSamples never reads past the allocation.
    const size_t remaining = buf.size() - (pos + 8);
    if (chunkSize > remaining) {
      chunkSize = static_cast<uint32_t>(remaining);
    }

    if (std::memcmp(chunkId, "fmt ", 4) == 0) {
      header = parseFmtChunk(buf.data() + pos + 8, chunkSize);
    } else if (std::memcmp(chunkId, "data", 4) == 0) {
      dataChunk = buf.data() + pos + 8;
      dataChunkSize = chunkSize;
    }

    pos += 8 + chunkSize;
    if (chunkSize % 2 != 0) ++pos;
  }

  if (!header.has_value() || dataChunk == nullptr) {
    throw std::runtime_error("WAV file missing fmt or data chunk: " + path);
  }

  WavPayload payload;
  payload.samples =
      decodeSamples(dataChunk, dataChunkSize, header->audioFormat, header->bitsPerSample);
  payload.header = *header;
  return payload;
}

}  // namespace

std::vector<float> readWavFile(const std::string& path) {
  auto payload = readWavPayload(path);
  auto samples = toMono(payload.samples, payload.header.numChannels);
  return resample(samples, payload.header.sampleRate, kTargetSampleRate);
}

std::vector<std::vector<float>> readWavFileChannels(const std::string& path, int32_t* sampleRate) {
  auto payload = readWavPayload(path);
  const int32_t channels = static_cast<int32_t>(payload.header.numChannels);
  if (sampleRate != nullptr) {
    *sampleRate = static_cast<int32_t>(payload.header.sampleRate);
  }
  const size_t frames = payload.samples.size() / static_cast<size_t>(channels);
  std::vector<std::vector<float>> out(static_cast<size_t>(channels));
  for (int32_t c = 0; c < channels; ++c) {
    out[c].resize(frames);
    for (size_t i = 0; i < frames; ++i) {
      out[c][i] = payload.samples[i * static_cast<size_t>(channels) + static_cast<size_t>(c)];
    }
  }
  return out;
}

std::vector<float> readRawPcmFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("Cannot open raw PCM file: " + path);
  }
  const auto byteCount = file.tellg();
  if (byteCount <= 0 || static_cast<size_t>(byteCount) % sizeof(float) != 0) {
    throw std::runtime_error("Raw PCM file size is not a multiple of sizeof(float): " + path);
  }
  // Same ceiling as the WAV reader: a raw PCM file has no header to bound it, and
  // the whole buffer is allocated up front, so cap it before the allocation.
  if (static_cast<std::size_t>(byteCount) > kMaxWavBytes) {
    throw std::runtime_error("Raw PCM file too large (max " + std::to_string(kMaxWavBytes) +
                             " bytes): " + path);
  }
  file.seekg(0, std::ios::beg);
  const size_t sampleCount = static_cast<size_t>(byteCount) / sizeof(float);
  std::vector<float> samples(sampleCount);
  file.read(reinterpret_cast<char*>(samples.data()), byteCount);
  if (static_cast<std::size_t>(file.gcount()) != static_cast<std::size_t>(byteCount)) {
    throw std::runtime_error("Raw PCM file read was truncated: " + path);
  }
  return samples;
}

bool isWavFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return false;
  }
  char header[12] = {};
  file.read(header, sizeof(header));
  if (file.gcount() != static_cast<std::streamsize>(sizeof(header)) ||
      std::memcmp(header + 8, "WAVE", 4) != 0) {
    return false;
  }
  // RF64 counts as a WAV container so it reaches the reader's explicit error
  // instead of being decoded as raw float32 PCM.
  return std::memcmp(header, "RIFF", 4) == 0 || std::memcmp(header, "RF64", 4) == 0;
}

}  // namespace margelo::nitro::onnx::speech
