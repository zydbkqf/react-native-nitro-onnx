// ------------------------------------------------------------------------------
// AudioFileReader.cpp
// ------------------------------------------------------------------------------
#include "AudioFileReader.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace margelo::nitro::onnx::speech {

namespace {

static_assert(std::endian::native == std::endian::little,
              "WAV reader assumes little-endian targets");

constexpr int32_t kTargetSampleRate = 16000;
// Frames decoded per block: keeps the scratch copies small without turning a
// 100 MB file into thousands of reads.
constexpr std::size_t kBlockFrames = 8192;
/**
 * Channel count ceiling. The fmt chunk declares channels in a u16, and a WAV
 * that claims 65535 of them makes one block buffer `kBlockFrames * channels *
 * bytesPerSample` - about 2 GiB for 32-bit samples - before a single frame is
 * decoded, which the duration cap cannot prevent because it bounds samples,
 * not the per-block scratch. 8 covers 7.1; speech input never needs more.
 */
constexpr std::size_t kMaxChannels = 8;
/** Bytes of a `fmt ` chunk the reader actually parses (WAVEFORMAT base fields). */
constexpr std::size_t kFmtBaseBytes = 16;

/**
 * Sample count allowed by `maxDurationSeconds`, or SIZE_MAX when the limit is
 * disabled (non-positive). The sample data is decoded block by block, so the
 * file itself is never resident; what must be resident is the decoded output,
 * because sherpa-onnx's offline API takes the whole utterance in a single
 * AcceptWaveformOffline call.
 */
std::size_t durationCapSamples(const ReadLimits& limits, uint32_t sampleRate) {
  if (!(limits.maxDurationSeconds > 0.0)) return SIZE_MAX;
  const double product = limits.maxDurationSeconds * static_cast<double>(sampleRate);
  // A limit large enough to overflow size_t is indistinguishable from "no limit"
  // for any file that can exist, and casting an out-of-range double is UB.
  if (!std::isfinite(product) || product >= static_cast<double>(SIZE_MAX)) return SIZE_MAX;
  return static_cast<std::size_t>(product);
}

struct WavHeader {
  uint16_t audioFormat = 0;
  uint16_t numChannels = 0;
  uint32_t sampleRate = 0;
  uint16_t bitsPerSample = 0;
};

struct WavLayout {
  WavHeader header;
  /** Byte offset of the first sample frame. */
  std::size_t dataOffset = 0;
  /** Bytes of sample data actually present, clamped to the file length. */
  std::size_t dataBytes = 0;
};

/** Bytes per single mono sample; 0 when the format is not supported. */
std::size_t bytesPerSampleOf(const WavHeader& h) {
  if (h.audioFormat == 1 && (h.bitsPerSample == 16 || h.bitsPerSample == 32)) {
    return h.bitsPerSample / 8u;
  }
  if (h.audioFormat == 3 && h.bitsPerSample == 32) {
    return 4;
  }
  return 0;
}

std::size_t frameBytesOf(const WavHeader& h) {
  return bytesPerSampleOf(h) * h.numChannels;
}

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
    throw std::runtime_error("Invalid WAV header: zero channels, zero sample rate, or zero bits per sample");
  }
  if (h.numChannels > kMaxChannels) {
    throw std::runtime_error("Unsupported WAV channel count: " + std::to_string(h.numChannels) +
                             " (max " + std::to_string(kMaxChannels) + ")");
  }
  if (bytesPerSampleOf(h) == 0) {
    throw std::runtime_error("Unsupported WAV sample format: format=" +
                             std::to_string(h.audioFormat) + " bits=" + std::to_string(h.bitsPerSample));
  }
  return h;
}

/**
 * Validates the container, then walks the chunk list reading only chunk headers
 * and the fmt chunk - the sample data stays on disk. Returns the layout with the
 * stream still positioned wherever the walk ended, so callers seek explicitly.
 */
WavLayout openWav(std::ifstream& file, const std::string& path) {
  file.seekg(0, std::ios::end);
  const auto fileSize = file.tellg();
  file.seekg(0, std::ios::beg);
  if (fileSize < 44) {
    throw std::runtime_error("File too small to be a valid WAV: " + path);
  }
  const std::size_t total = static_cast<std::size_t>(fileSize);

  // RF64 describes its chunk sizes through a ds64 chunk, so the walk below
  // would misread it; reject from the 12-byte header before touching the rest.
  char magic[12] = {};
  file.read(magic, sizeof(magic));
  if (file.gcount() != static_cast<std::streamsize>(sizeof(magic))) {
    throw std::runtime_error("Invalid WAV header: " + path);
  }
  if (std::memcmp(magic, "RF64", 4) == 0 && std::memcmp(magic + 8, "WAVE", 4) == 0) {
    throw std::runtime_error(
        "RF64 WAV files are not supported; convert to classic RIFF/WAVE or raw PCM: " + path);
  }
  if (std::memcmp(magic, "RIFF", 4) != 0 || std::memcmp(magic + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("Not a valid WAV file: " + path);
  }

  std::optional<WavHeader> header;
  std::optional<std::pair<std::size_t, std::size_t>> data;  // offset, bytes
  std::size_t pos = 12;

  while (pos + 8 <= total) {
    char chunkId[4] = {};
    uint32_t chunkSize = 0;
    file.seekg(static_cast<std::streamoff>(pos), std::ios::beg);
    file.read(chunkId, sizeof(chunkId));
    file.read(reinterpret_cast<char*>(&chunkSize), sizeof(chunkSize));
    if (file.gcount() != static_cast<std::streamsize>(sizeof(chunkSize))) break;

    // A hand-crafted file can declare more bytes than exist; clamp so the walk
    // stays inside the file and the data size never exceeds what is readable.
    const std::size_t remaining = total - (pos + 8);
    if (static_cast<std::size_t>(chunkSize) > remaining) {
      chunkSize = static_cast<uint32_t>(remaining);
    }

    if (std::memcmp(chunkId, "fmt ", 4) == 0) {
      // Only the 16 base bytes are parsed; WAVEFORMATEX extensions live past
      // them. Reading the declared length would let a crafted header ask for an
      // allocation sized in gigabytes even though nothing past byte 16 is used.
      uint8_t fmt[kFmtBaseBytes] = {};
      const std::size_t toRead = std::min<std::size_t>(chunkSize, sizeof(fmt));
      file.read(reinterpret_cast<char*>(fmt), static_cast<std::streamsize>(toRead));
      if (static_cast<std::size_t>(file.gcount()) != toRead) {
        throw std::runtime_error("WAV fmt chunk is truncated: " + path);
      }
      header = parseFmtChunk(fmt, toRead);
    } else if (std::memcmp(chunkId, "data", 4) == 0 && !data.has_value()) {
      data = std::make_pair(pos + 8, static_cast<std::size_t>(chunkSize));
    }

    pos += 8 + chunkSize;
    if (chunkSize % 2 != 0) ++pos;
  }

  if (!header.has_value() || !data.has_value()) {
    throw std::runtime_error("WAV file missing fmt or data chunk: " + path);
  }

  WavLayout layout;
  layout.header = *header;
  layout.dataOffset = data->first;
  layout.dataBytes = data->second / frameBytesOf(*header) * frameBytesOf(*header);
  return layout;
}

/** Reads one block of raw frames, throwing when the file ends early. */
void readBlock(std::ifstream& file, uint8_t* buffer, std::size_t bytes) {
  file.read(reinterpret_cast<char*>(buffer), static_cast<std::streamsize>(bytes));
  if (static_cast<std::size_t>(file.gcount()) != bytes) {
    throw std::runtime_error("WAV file ended inside its data chunk");
  }
}

/** Downmixes `frames` interleaved frames into mono, straight into `mono`. */
void downmixBlock(const uint8_t* raw, std::size_t frames, const WavHeader& h, float* mono) {
  const uint16_t channels = h.numChannels;
  const float inv = 1.0f / static_cast<float>(channels);
  const std::size_t bytesPerSample = bytesPerSampleOf(h);

  for (std::size_t i = 0; i < frames; ++i) {
    float sum = 0.0f;
    const uint8_t* frame = raw + i * channels * bytesPerSample;
    for (uint16_t c = 0; c < channels; ++c) {
      const uint8_t* sample = frame + c * bytesPerSample;
      if (h.audioFormat == 3) {
        float value = 0.0f;
        std::memcpy(&value, sample, sizeof(float));
        sum += value;
      } else if (bytesPerSample == 2) {
        int16_t value = 0;
        std::memcpy(&value, sample, sizeof(int16_t));
        sum += static_cast<float>(value) * (1.0f / 32768.0f);
      } else {
        int32_t value = 0;
        std::memcpy(&value, sample, sizeof(int32_t));
        sum += static_cast<float>(value) * (1.0f / 2147483648.0f);
      }
    }
    mono[i] = sum * inv;
  }
}

}  // namespace

std::vector<float> readWavFile(const std::string& path, const ReadLimits& limits) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Cannot open WAV file: " + path);
  }
  WavLayout layout = openWav(file, path);
  const WavHeader& header = layout.header;
  const std::size_t frameBytes = frameBytesOf(header);
  const std::size_t frames = layout.dataBytes / frameBytes;
  // The resampled length is computed in double first: `frames` comes from a
  // header-declared byte count, and `ceil()` is only safe to cast once it is
  // known to be finite and inside size_t.
  const bool needsResample = header.sampleRate != static_cast<uint32_t>(kTargetSampleRate);
  const double outSizeExact =
      needsResample ? std::ceil(static_cast<double>(frames) * kTargetSampleRate /
                                static_cast<double>(header.sampleRate))
                    : static_cast<double>(frames);
  if (!(outSizeExact >= 0.0) || !(outSizeExact < static_cast<double>(SIZE_MAX))) {
    throw std::runtime_error("WAV decoded length is out of range: " + path);
  }
  const std::size_t outSize = static_cast<std::size_t>(outSizeExact);
  if (outSize > durationCapSamples(limits, kTargetSampleRate)) {
    throw std::runtime_error("WAV is too long: " + std::to_string(outSize) + " samples decoded (max " +
                             std::to_string(limits.maxDurationSeconds) + "s): " + path);
  }

  std::vector<float> out(outSize);
  if (frames == 0) return out;

  file.seekg(static_cast<std::streamoff>(layout.dataOffset), std::ios::beg);
  // Sized to the frames this file actually has: a header that declares one
  // frame must not allocate a full block's worth of scratch.
  const std::size_t blockFrames = std::min(kBlockFrames, frames);
  std::vector<uint8_t> raw(blockFrames * frameBytes);
  std::vector<float> mono(blockFrames);

  if (!needsResample) {
    // Already 16 kHz: decode block by block straight into the result - the only
    // full-size buffer is the one sherpa needs.
    std::size_t done = 0;
    while (done < frames) {
      const std::size_t n = std::min(kBlockFrames, frames - done);
      readBlock(file, raw.data(), n * frameBytes);
      downmixBlock(raw.data(), n, header, mono.data());
      std::memcpy(out.data() + done, mono.data(), n * sizeof(float));
      done += n;
    }
    return out;
  }

  // Linear interpolation, driven block by block. `ratio` is source frames per
  // output sample, and each output sample needs its source frame plus the next
  // one; when the neighbour falls into the following block the wait is one
  // round, not a full stream in memory.
  const double ratio = static_cast<double>(header.sampleRate) / static_cast<double>(kTargetSampleRate);
  std::size_t nextOut = 0;
  std::size_t globalFrame = 0;
  float previousFrame = 0.0f;

  while (globalFrame < frames && nextOut < outSize) {
    const std::size_t n = std::min(kBlockFrames, frames - globalFrame);
    readBlock(file, raw.data(), n * frameBytes);
    downmixBlock(raw.data(), n, header, mono.data());

    // Highest source frame with a right neighbour inside this block.
    const std::size_t limit = globalFrame + n - 1;
    while (nextOut < outSize) {
      const double srcPos = static_cast<double>(nextOut) * ratio;
      const std::size_t idx = static_cast<std::size_t>(srcPos);
      if (idx + 1 > limit) break;
      const double frac = srcPos - static_cast<double>(idx);
      // idx is either inside this block or exactly the last frame of the
      // previous one (a blocked interpolation can never lag further behind).
      const float left = idx == globalFrame ? mono[0]
                         : idx == globalFrame - 1 ? previousFrame
                                                 : mono[idx - globalFrame];
      const float right = mono[idx + 1 - globalFrame];
      out[nextOut] = static_cast<float>(left * (1.0 - frac) + right * frac);
      ++nextOut;
    }

    previousFrame = mono[n - 1];
    globalFrame += n;
  }

  // Tail: the last input frame has no right neighbour, so it is repeated as-is.
  while (nextOut < outSize) {
    out[nextOut] = previousFrame;
    ++nextOut;
  }
  return out;
}

/**
 * Reads every channel at the file's native rate, so the duration cap is applied
 * at that rate rather than at 16 kHz.
 */
std::vector<std::vector<float>> readWavFileChannels(const std::string& path, int32_t* sampleRate,
                                                    const ReadLimits& limits) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw std::runtime_error("Cannot open WAV file: " + path);
  }
  WavLayout layout = openWav(file, path);
  const WavHeader& header = layout.header;
  const std::size_t channels = header.numChannels;
  const std::size_t bytesPerSample = bytesPerSampleOf(header);
  const std::size_t frames = layout.dataBytes / frameBytesOf(header);
  // Every channel is kept at its native rate here, so the bound is on the total
  // sample count this hands back rather than on the file duration; dividing
  // avoids an overflow that `frames * channels` could hit on a sparse file.
  const std::size_t sampleCap = durationCapSamples(limits, kTargetSampleRate);
  if (channels > 0 && frames > sampleCap / channels) {
    throw std::runtime_error("WAV is too long: " + std::to_string(frames) + " frames x " +
                             std::to_string(channels) + " channels (" +
                             std::to_string(limits.maxDurationSeconds) + "s of 16 kHz mono max): " +
                             path);
  }
  if (sampleRate != nullptr) {
    *sampleRate = static_cast<int32_t>(header.sampleRate);
  }

  std::vector<std::vector<float>> out(channels);
  for (auto& channel : out) channel.resize(frames);
  if (frames == 0) return out;

  file.seekg(static_cast<std::streamoff>(layout.dataOffset), std::ios::beg);
  std::vector<uint8_t> raw(std::min(kBlockFrames, frames) * frameBytesOf(header));
  const float scale = bytesPerSample == 2 ? 1.0f / 32768.0f : 1.0f / 2147483648.0f;

  std::size_t done = 0;
  while (done < frames) {
    const std::size_t n = std::min(kBlockFrames, frames - done);
    readBlock(file, raw.data(), n * frameBytesOf(header));
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t c = 0; c < channels; ++c) {
        const uint8_t* sample = raw.data() + (i * channels + c) * bytesPerSample;
        float value = 0.0f;
        if (header.audioFormat == 3) {
          std::memcpy(&value, sample, sizeof(float));
        } else if (bytesPerSample == 2) {
          int16_t s = 0;
          std::memcpy(&s, sample, sizeof(int16_t));
          value = static_cast<float>(s) * scale;
        } else {
          int32_t s = 0;
          std::memcpy(&s, sample, sizeof(int32_t));
          value = static_cast<float>(s) * scale;
        }
        out[c][done + i] = value;
      }
    }
    done += n;
  }
  return out;
}

std::vector<float> readRawPcmFile(const std::string& path, const ReadLimits& limits) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    throw std::runtime_error("Cannot open raw PCM file: " + path);
  }
  const auto byteCount = file.tellg();
  if (byteCount <= 0 || static_cast<size_t>(byteCount) % sizeof(float) != 0) {
    throw std::runtime_error("Raw PCM file size is not a multiple of sizeof(float): " + path);
  }
  // Raw PCM carries no header, so the byte cap is the only bound before the
  // buffer is allocated; the decoded samples are one contiguous float array with
  // no intermediate copies, so bytes bound the peak directly.
  if (limits.maxFileBytes > 0 && static_cast<std::size_t>(byteCount) > limits.maxFileBytes) {
    throw std::runtime_error("Raw PCM file too large (max " + std::to_string(limits.maxFileBytes) +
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
