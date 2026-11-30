// ------------------------------------------------------------------------------
// VadEngine.hpp
// Voice Activity Detection wrapper with a sliding pre-buffer queue.
//
// Problem: sherpa-onnx emits onSpeechStart asynchronously after it has already
// processed the first few frames of speech. The leading audio is therefore
// missing from the segment returned at onSpeechEnd.
//
// Solution: keep a fixed-size sliding buffer of raw PCM. When speech starts,
// the pre-buffer is prepended to the VAD output, preserving the first frames.
// ------------------------------------------------------------------------------
#pragma once

#include "AudioUtils.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <thread>
#include <vector>

// Forward declaration for sherpa-onnx C API.
struct SherpaOnnxVoiceActivityDetector;

namespace margelo::nitro::onnx::speech {

/** Native VAD configuration before conversion from the generated VadConfig. */
struct VadEngineConfig {
  std::string modelPath;
  float threshold = 0.5f;
  float minSilenceDuration = 0.5f;
  float minSpeechDuration = 0.25f;
  int32_t preBufferMs = 300;
  bool debug = false;
};

/** One buffered or emitted speech segment with raw float samples. */
struct VadEngineSegment {
  float startMs = 0.0f;
  float endMs = 0.0f;
  std::vector<float> samples;
};

/** Options for VadEngine::trimSilence. */
struct VadTrimParams {
  int32_t padMs = 120;
  int32_t mergeGapMs = 0;
  bool keepAudioWhenSilent = false;
};

/** Output of a one-shot trim: concatenated audio plus its source spans. */
struct VadTrimOutcome {
  std::vector<float> samples;
  /** Source spans in the ORIGINAL buffer, i.e. offsets, not output offsets. */
  std::vector<VadEngineSegment> segments;
};

/** Consumer callbacks. Implemented by the Nitro hybrid object. */
class VadListener {
 public:
  virtual ~VadListener() = default;
  virtual void onSpeechStart(const VadEngineSegment& segment) = 0;
  virtual void onSpeechEnd(const VadEngineSegment& segment) = 0;
  virtual void onError(const std::string& error) = 0;
};

/**
 * Thread-safe VAD engine.
 *
 * All heavy work (sherpa-onnx inference) is performed on a background thread
 * so that JS never blocks. A dedicated processor thread consumes audio from
 * an input queue and emits segments through the listener.
 */
class VadEngine final {
 public:
  VadEngine() = default;
  ~VadEngine();

  VadEngine(const VadEngine&) = delete;
  VadEngine& operator=(const VadEngine&) = delete;

  /** Initialize the sherpa-onnx VAD. Must be called before processing. */
  void initialize(const VadEngineConfig& config, std::shared_ptr<VadListener> listener);

  /** Return true if the VAD has been initialized. */
  bool isInitialized() const;

  /** Feed a chunk of 16 kHz mono f32 PCM audio. Non-blocking. Takes ownership. */
  void acceptWaveform(std::vector<float> samples);

  /** Return any buffered segments without waiting for speech end. */
  std::vector<VadEngineSegment> pullSegments();

  /**
   * Flush the in-flight turn: sherpa-onnx is told the stream ended, so the
   * trailing audio that does not fill a whole VAD window is emitted too.
   * Asynchronous; pull the result via pullSegments().
   */
  void flush();

  /**
   * Flush and block until the processor thread has finished that flush, then
   * return every segment queued so far (including the flushed tail).
   *
   * Waiting on the flush-completed signal instead of polling for "some segment
   * appeared" is what guarantees the tail is in the result: a stale segment
   * already sitting in the queue would otherwise satisfy a poll immediately and
   * hide the fact that the flush had not run yet.
   */
  std::vector<VadEngineSegment> flushAndCollect(int32_t timeoutMs);

  /** Reset VAD state and pre-buffer. */
  void reset();

  /**
   * One-shot silence trim over a whole buffer.
   *
   * Runs on a second detector that this engine owns privately, so the streaming
   * detector (and its in-flight turn) is untouched. Blocking; the caller runs it
   * on a background thread.
   */
  VadTrimOutcome trimSilence(const std::vector<float>& samples, const VadTrimParams& options);

  /** Release native resources. */
  void dispose();

 private:
  void processLoop();

  /** Lazily create the trim detector. Requires trimMutex_ to be held. */
  const SherpaOnnxVoiceActivityDetector* ensureTrimDetector();

  std::weak_ptr<VadListener> listener_;

  const SherpaOnnxVoiceActivityDetector* vad_ = nullptr;
  VadEngineConfig config_;
  std::atomic<bool> initialized_{false};
  std::atomic<bool> stop_{false};
  std::atomic<bool> resetRequested_{false};
  std::atomic<bool> flushRequested_{false};

  // Input queue.
  std::mutex inputMutex_;
  std::condition_variable inputCv_;
  std::queue<std::vector<float>> inputQueue_;

  // Sliding pre-buffer. Always holds the most recent N milliseconds of audio.
  std::mutex preBufferMutex_;
  std::deque<float> preBuffer_;
  size_t preBufferCapacity_ = 0;

  // Output segments waiting to be pulled.
  std::mutex outputMutex_;
  std::vector<VadEngineSegment> pendingSegments_;

  // Flush completion handshake. flush() clears the flag, the processor thread
  // sets it after SherpaOnnxVoiceActivityDetectorFlush and the drain that
  // follows it, and flushAndCollect() waits for it.
  std::mutex flushMutex_;
  std::condition_variable flushCv_;
  bool flushDone_ = true;

  // Processor thread.
  std::thread processorThread_;

  // Detector reserved for trimSilence(), so one-shot trims never disturb the
  // streaming detector (which may hold half a turn, a pre-buffer and a clock).
  std::mutex trimMutex_;
  const SherpaOnnxVoiceActivityDetector* trimVad_ = nullptr;

  // Stream time tracking. Only touched by the processor thread.
  float streamMs_ = 0.0f;
  bool inSpeech_ = false;
  float currentSpeechStartMs_ = 0.0f;
  std::vector<float> currentSpeechSamples_;
};

}  // namespace margelo::nitro::onnx::speech
