// ------------------------------------------------------------------------------
// VadEngine.cpp
// ------------------------------------------------------------------------------
#include "VadEngine.hpp"

#include "ModelPaths.hpp"

#include "sherpa-onnx/c-api/c-api.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace margelo::nitro::onnx::speech {

namespace {

constexpr int32_t kSampleRate = 16000;

SherpaOnnxVadModelConfig makeModelConfig(const VadEngineConfig& config) {
  SherpaOnnxVadModelConfig vadConfig;
  std::memset(&vadConfig, 0, sizeof(vadConfig));
  vadConfig.silero_vad.model = config.modelPath.c_str();
  vadConfig.silero_vad.threshold = config.threshold;
  vadConfig.silero_vad.min_silence_duration = config.minSilenceDuration;
  vadConfig.silero_vad.min_speech_duration = config.minSpeechDuration;
  // Silero expects 512-sample frames at 16 kHz; 0 leaves the frame splitter
  // unconfigured, which upstream also treats as "use the default" only for some
  // builds, so set it explicitly.
  vadConfig.silero_vad.window_size = 512;
  vadConfig.sample_rate = kSampleRate;
  vadConfig.num_threads = 1;
  vadConfig.debug = config.debug ? 1 : 0;
  return vadConfig;
}

}  // namespace

VadEngine::~VadEngine() {
  dispose();
}

void VadEngine::initialize(const VadEngineConfig& config, std::shared_ptr<VadListener> listener) {
  dispose();

  if (!config.modelPath.empty()) {
    requireRegularFile(config.modelPath, "VAD model");
  }

  // config_ is read by ensureTrimDetector() on the JS/trim thread, so it has to
  // be written under the same mutex as that read; trimSilence() may already be
  // running while this object is re-initialized. Everywhere else uses this
  // local copy, which cannot be touched by another thread.
  {
    std::lock_guard<std::mutex> lock(trimMutex_);
    config_ = config;
  }
  listener_ = std::move(listener);
  preBufferCapacity_ = static_cast<size_t>(msToSamples(config.preBufferMs));
  preBuffer_.clear();
  streamMs_ = 0.0f;
  inSpeech_ = false;

  SherpaOnnxVadModelConfig vadConfig = makeModelConfig(config);

  // The second argument is buffer_size_in_seconds, i.e. how much audio the
  // detector keeps internally before Front/Pop. Passing milliseconds here used
  // to allocate 300 s (~19 MB) instead of the intended 0.3 s. This is separate
  // from our own sliding pre-buffer, and it has to be large enough to hold a
  // whole utterance when the caller feeds big chunks, so use the upstream
  // default of 30 s rather than the pre-buffer length.
  vad_ = SherpaOnnxCreateVoiceActivityDetector(&vadConfig, 30.0f);
  if (vad_ == nullptr) {
    throw std::runtime_error("Failed to create sherpa-onnx VAD");
  }

  initialized_ = true;
  stop_ = false;
  resetRequested_ = false;
  processorThread_ = std::thread(&VadEngine::processLoop, this);
}

bool VadEngine::isInitialized() const {
  return initialized_.load();
}

void VadEngine::acceptWaveform(std::vector<float> samples) {
  {
    std::lock_guard<std::mutex> lock(inputMutex_);
    inputQueue_.emplace(std::move(samples));
  }
  inputCv_.notify_one();
}

std::vector<VadEngineSegment> VadEngine::pullSegments() {
  std::lock_guard<std::mutex> lock(outputMutex_);
  std::vector<VadEngineSegment> result = std::move(pendingSegments_);
  pendingSegments_.clear();
  return result;
}

void VadEngine::flush() {
  if (!initialized_.load() || stop_.load()) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(flushMutex_);
    flushDone_ = false;
  }
  flushRequested_ = true;
  {
    std::lock_guard<std::mutex> lock(inputMutex_);
    // Empty chunk = sentinel that only wakes the processor thread.
    inputQueue_.emplace();
  }
  inputCv_.notify_one();
}

std::vector<VadEngineSegment> VadEngine::flushAndCollect(int32_t timeoutMs) {
  flush();

  std::unique_lock<std::mutex> lock(flushMutex_);
  // An idle detector finishes the flush in one pass, so this normally returns
  // immediately; the timeout only bounds a wedged processor thread.
  flushCv_.wait_for(lock, std::chrono::milliseconds(timeoutMs),
                    [this] { return flushDone_; });
  return pullSegments();
}

void VadEngine::reset() {
  {
    std::lock_guard<std::mutex> lock(inputMutex_);
    std::queue<std::vector<float>> empty;
    inputQueue_.swap(empty);
  }
  {
    std::lock_guard<std::mutex> lock(preBufferMutex_);
    preBuffer_.clear();
  }
  {
    std::lock_guard<std::mutex> lock(outputMutex_);
    pendingSegments_.clear();
  }

  // Clear the sherpa VAD on the processor thread to avoid racing with accept.
  resetRequested_ = true;
  inputCv_.notify_one();
}

void VadEngine::dispose() {
  stop_ = true;
  inputCv_.notify_all();
  if (processorThread_.joinable()) {
    processorThread_.join();
  }
  if (vad_) {
    SherpaOnnxDestroyVoiceActivityDetector(vad_);
    vad_ = nullptr;
  }
  {
    std::lock_guard<std::mutex> lock(trimMutex_);
    if (trimVad_) {
      SherpaOnnxDestroyVoiceActivityDetector(trimVad_);
      trimVad_ = nullptr;
    }
  }
  initialized_ = false;
  listener_.reset();
}

const SherpaOnnxVoiceActivityDetector* VadEngine::ensureTrimDetector() {
  if (trimVad_ == nullptr) {
    SherpaOnnxVadModelConfig vadConfig = makeModelConfig(config_);
    trimVad_ = SherpaOnnxCreateVoiceActivityDetector(&vadConfig, 30.0f);
  }
  return trimVad_;
}

VadTrimOutcome VadEngine::trimSilence(const std::vector<float>& samples,
                                     const VadTrimParams& options) {
  if (!initialized_.load()) {
    throw std::runtime_error("VAD is not initialized");
  }

  VadTrimOutcome result;
  const size_t total = samples.size();
  if (total == 0) {
    return result;
  }

  std::lock_guard<std::mutex> lock(trimMutex_);
  const SherpaOnnxVoiceActivityDetector* detector = ensureTrimDetector();
  if (detector == nullptr) {
    throw std::runtime_error("Failed to create sherpa-onnx VAD for trimming");
  }

  // The detector is stateful: Reset (not Clear, which only drops the segment
  // queue) also resets the model's hidden state, the ring buffer and the
  // half-filled window, so a previous trim cannot leak into this call. Without
  // it the second trim on the same object reported garbage offsets.
  SherpaOnnxVoiceActivityDetectorReset(detector);

  struct Span {
    int64_t start;  // samples, absolute in `samples`
    int64_t end;
  };
  std::vector<Span> spans;

  auto drain = [&]() {
    while (!SherpaOnnxVoiceActivityDetectorEmpty(detector)) {
      const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(detector);
      if (seg == nullptr) {
        break;
      }
      if (seg->start >= 0 && seg->n > 0) {
        spans.push_back({static_cast<int64_t>(seg->start),
                         static_cast<int64_t>(seg->start) + seg->n});
      }
      SherpaOnnxDestroySpeechSegment(seg);
      SherpaOnnxVoiceActivityDetectorPop(detector);
    }
  };

  // Feed in bounded chunks: the detector keeps a 30 s internal ring buffer, so a
  // huge single AcceptWaveform would overflow it for long recordings. Draining
  // between chunks keeps it bounded.
  constexpr size_t kFeedChunk = 4096;
  for (size_t pos = 0; pos < total; pos += kFeedChunk) {
    const size_t n = std::min(kFeedChunk, total - pos);
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(detector, samples.data() + pos,
                                                 static_cast<int32_t>(n));
    drain();
  }

  // Flush pushes the trailing samples that do not fill a full window into the
  // ring buffer, so the last turn is emitted with its real tail.
  SherpaOnnxVoiceActivityDetectorFlush(detector);
  drain();

  const int64_t padSamples =
      static_cast<int64_t>(std::max(0, options.padMs)) * kSampleRate / 1000;
  const int64_t mergeGapSamples =
      static_cast<int64_t>(std::max(0, options.mergeGapMs)) * kSampleRate / 1000;

  if (spans.empty()) {
    if (options.keepAudioWhenSilent) {
      result.samples = samples;
    }
    return result;
  }

  // Pad, clamp, then merge. Padding is applied before merging so two turns
  // separated by a small gap become one continuous span.
  std::vector<Span> padded;
  padded.reserve(spans.size());
  for (const auto& span : spans) {
    padded.push_back({std::max<int64_t>(0, span.start - padSamples),
                      std::min<int64_t>(static_cast<int64_t>(total), span.end + padSamples)});
  }

  std::vector<Span> merged;
  for (const auto& span : padded) {
    if (!merged.empty() && span.start <= merged.back().end + mergeGapSamples) {
      merged.back().end = std::max(merged.back().end, span.end);
    } else {
      merged.push_back(span);
    }
  }

  size_t totalOut = 0;
  for (const auto& span : merged) {
    if (span.end > span.start) {
      totalOut += static_cast<size_t>(span.end - span.start);
    }
  }

  result.samples.reserve(totalOut);
  result.segments.reserve(merged.size());
  for (const auto& span : merged) {
    if (span.end <= span.start) {
      continue;
    }
    result.samples.insert(result.samples.end(), samples.begin() + span.start,
                          samples.begin() + span.end);
    VadEngineSegment segment;
    segment.startMs = static_cast<float>(span.start) * 1000.0f / kSampleRate;
    segment.endMs = static_cast<float>(span.end) * 1000.0f / kSampleRate;
    // The caller already has the concatenated buffer; per-segment audio would
    // duplicate it across the JSI boundary.
    result.segments.push_back(std::move(segment));
  }

  return result;
}

void VadEngine::processLoop() {
  while (!stop_) {
    std::vector<float> chunk;
    {
      std::unique_lock<std::mutex> lock(inputMutex_);
      inputCv_.wait(lock, [this]() { return stop_ || resetRequested_ || !inputQueue_.empty(); });
      if (stop_) {
        break;
      }
      if (resetRequested_.exchange(false)) {
        if (vad_) {
          SherpaOnnxVoiceActivityDetectorClear(vad_);
        }
        inSpeech_ = false;
        currentSpeechSamples_.clear();
        streamMs_ = 0.0f;
      }
      if (inputQueue_.empty()) {
        continue;
      }
      chunk = std::move(inputQueue_.front());
      inputQueue_.pop();
    }

    // An empty chunk is our flush sentinel: it carries no audio, but it wakes
    // the processor so the in-flight turn (including the tail that does not
    // fill a full window) is emitted instead of being dropped.
    bool flushed = false;
    if (chunk.empty()) {
      if (!flushRequested_.exchange(false)) {
        continue;
      }
      flushed = true;
      SherpaOnnxVoiceActivityDetectorFlush(vad_);
    }

    std::shared_ptr<VadListener> listener = listener_.lock();

    if (!flushed) {
      // Update the sliding pre-buffer with the newest chunk. This is the key
      // mechanism that preserves leading audio for onSpeechStart/onSpeechEnd.
      {
      std::lock_guard<std::mutex> lock(preBufferMutex_);
      preBuffer_.insert(preBuffer_.end(), chunk.begin(), chunk.end());
      while (preBuffer_.size() > preBufferCapacity_) {
        preBuffer_.pop_front();
      }
    }

    // Feed audio to sherpa-onnx on the background thread.
    SherpaOnnxVoiceActivityDetectorAcceptWaveform(vad_, chunk.data(), static_cast<int32_t>(chunk.size()));
    streamMs_ += samplesToMs(static_cast<int32_t>(chunk.size()));

    const bool speechDetected = SherpaOnnxVoiceActivityDetectorDetected(vad_) != 0;

    if (speechDetected && !inSpeech_) {
      // Transition to speech: the sliding pre-buffer already contains the
      // triggering chunk, so the segment starts exactly where the buffered
      // audio starts. Deriving startMs from the buffer length keeps it in sync
      // with the samples we hand out (it used to subtract the chunk duration
      // twice, reporting a timestamp one chunk earlier than the audio).
      inSpeech_ = true;
      {
        std::lock_guard<std::mutex> lock(preBufferMutex_);
        currentSpeechSamples_.assign(preBuffer_.begin(), preBuffer_.end());
      }
      currentSpeechStartMs_ =
          streamMs_ - samplesToMs(static_cast<int32_t>(currentSpeechSamples_.size()));

      VadEngineSegment startSegment;
      startSegment.startMs = currentSpeechStartMs_;
      startSegment.endMs = streamMs_;
      startSegment.samples = currentSpeechSamples_;
      if (listener) {
        listener->onSpeechStart(startSegment);
      }
    }

    else if (inSpeech_) {
      // Accumulate subsequent chunks into the active speech buffer.
      // (On the iteration where speech is first detected, the pre-buffer
      // already contains the triggering chunk, so we skip it here.)
      currentSpeechSamples_.insert(currentSpeechSamples_.end(), chunk.begin(), chunk.end());
    }
    }  // if (!flushed)

    // Drain completed segments from sherpa-onnx. The segment returned by Front
    // does not include our pre-buffer, so we emit the accumulated buffer
    // instead. Timing is taken from our stream clock for consistency.
    while (!SherpaOnnxVoiceActivityDetectorEmpty(vad_)) {
      const SherpaOnnxSpeechSegment* seg = SherpaOnnxVoiceActivityDetectorFront(vad_);
      if (seg == nullptr) {
        break;
      }

      VadEngineSegment endSegment;
      if (inSpeech_ && !currentSpeechSamples_.empty()) {
        // Preferred path: our accumulated buffer carries the pre-roll that
        // sherpa's own segment lacks.
        endSegment.samples = std::move(currentSpeechSamples_);
        endSegment.startMs = currentSpeechStartMs_;
        endSegment.endMs = streamMs_;
        currentSpeechSamples_.clear();
        inSpeech_ = false;
      } else {
        // Fallback for segments we never latched onto - a second queued segment
        // in this same drain loop, or a segment that completed before speech
        // was observed. Previously these came out with an empty sample vector
        // (the buffer had been moved out) and a stale startMs; take sherpa's
        // own audio and absolute sample offset instead.
        endSegment.samples.assign(seg->samples, seg->samples + seg->n);
        endSegment.startMs = seg->start >= 0
                                 ? static_cast<float>(seg->start) * 1000.0f / kSampleRate
                                 : streamMs_ - samplesToMs(seg->n);
        endSegment.endMs = endSegment.startMs + samplesToMs(seg->n);
      }

      SherpaOnnxDestroySpeechSegment(seg);
      SherpaOnnxVoiceActivityDetectorPop(vad_);

      {
        std::lock_guard<std::mutex> lock(outputMutex_);
        pendingSegments_.push_back(endSegment);
      }
      if (listener) {
        listener->onSpeechEnd(endSegment);
      }

      inSpeech_ = false;
    }

    if (flushed) {
      {
        std::lock_guard<std::mutex> lock(flushMutex_);
        flushDone_ = true;
      }
      flushCv_.notify_all();
    }
  }
}

}  // namespace margelo::nitro::onnx::speech
