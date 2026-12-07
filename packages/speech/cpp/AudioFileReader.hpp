// ------------------------------------------------------------------------------
// AudioFileReader.hpp
// Minimal WAV reader that outputs 16 kHz mono f32 PCM.
// Supports s16 and f32 sample formats; resamples from other rates via linear
// interpolation.
// ------------------------------------------------------------------------------
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace margelo::nitro::onnx::speech {

/**
 * Limits applied while decoding an audio file into memory.
 *
 * Two bounds are needed because the offline API has to receive the whole
 * utterance in one call, while only one of the two container shapes declares
 * its own length:
 * - WAV carries sample rate and duration in its header, so it is bounded by
 *   `maxDurationSeconds` and is never read into memory in full.
 * - Raw PCM has only a byte count, so it is bounded by `maxFileBytes`.
 *
 * A non-positive value disables the corresponding limit.
 */
struct ReadLimits {
  /** Cap on the file size in bytes; applies to raw PCM, which declares no duration. */
  std::size_t maxFileBytes = 256u * 1024u * 1024u;
  /** Cap on the decoded length in seconds of audio. */
  double maxDurationSeconds = 3600.0;
};

/**
 * Read a WAV file and return 16 kHz mono f32 PCM samples.
 * Throws std::runtime_error on invalid format, I/O failure, or when the decoded
 * length exceeds `limits.maxDurationSeconds`.
 */
std::vector<float> readWavFile(const std::string& path,
                               const ReadLimits& limits = ReadLimits{});

/**
 * Read a WAV file without downmixing or resampling, one vector per channel.
 * `sampleRate` receives the native sample rate of the file.
 */
std::vector<std::vector<float>> readWavFileChannels(const std::string& path, int32_t* sampleRate,
                                                    const ReadLimits& limits = ReadLimits{});

/**
 * Read a raw PCM file (16 kHz mono f32le) and return the samples directly.
 * Throws when the file exceeds `limits.maxFileBytes`.
 */
std::vector<float> readRawPcmFile(const std::string& path,
                                  const ReadLimits& limits = ReadLimits{});

/**
 * Sniff RIFF/WAVE magic bytes, so a container is recognised by content rather
 * than by a lowercase ".wav" suffix.
 */
bool isWavFile(const std::string& path);

}  // namespace margelo::nitro::onnx::speech
