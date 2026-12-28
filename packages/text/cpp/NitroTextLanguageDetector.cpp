#include "NitroTextLanguageDetector.hpp"

#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <utility>
#include <variant>

#include <NitroModules/Null.hpp>
#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "base/grapheme.hpp"
#include "base/sentence_spans.hpp"
#include "base/sha256.hpp"
#include "base/utf8_offset.hpp"
#include "lid/fasttext_lid_adapter.hpp"
#include "platform/ModelBytes.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::FasttextLidAdapter;
using ::nitro::onnx::text::LanguagePrediction;
using ::nitro::onnx::text::SentenceSpanIn;
using ::nitro::onnx::text::SpanCheck;
using ::nitro::onnx::text::SpanCheckError;
using ::nitro::onnx::text::Utf16ByteIndex;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::checkSentenceSpans;
using ::nitro::onnx::text::graphemeCount;
using ::nitro::onnx::text::kGraphemeRevision;
using ::nitro::onnx::text::sha256Hex;
using ::nitro::onnx::text::validateUtf8;
using ::nitro::onnx::text::platform::readModelBytes;

// `T | null` crosses as optional<variant<NullType, T>>: the optional maps to
// `undefined`, so "no value" must be the NullType arm to reach JS as `null`
// (the same shape the readability report uses).
using NullableString = std::optional<std::variant<nitro::NullType, std::string>>;
using NullableNumber = std::optional<std::variant<nitro::NullType, double>>;

NullableString noString() {
  return NullableString(std::variant<nitro::NullType, std::string>(nitro::null));
}

NullableNumber noNumber() {
  return NullableNumber(std::variant<nitro::NullType, double>(nitro::null));
}

bool isWhitespaceOnly(const std::string& text) {
  for (char character : text) {
    if (character != ' ' && character != '\t' && character != '\n' && character != '\r') {
      return false;
    }
  }
  return true;
}

/** Integral check for a JS number that must become a span or a count. */
bool toCount(double value, size_t& out) {
  // The 2^53 bound keeps the cast defined: beyond it a double can no longer
  // represent every integer, so "integral" is not a meaningful question.
  constexpr double kMaxExact = 9007199254740992.0;
  if (!std::isfinite(value) || value < 0 || value > kMaxExact || std::trunc(value) != value) {
    return false;
  }
  out = static_cast<size_t>(value);
  return true;
}

bool toOffset(double value, int32_t& out) {
  if (!std::isfinite(value) || value != std::trunc(value) ||
      value < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
      value > static_cast<double>(std::numeric_limits<int32_t>::max())) {
    return false;
  }
  out = static_cast<int32_t>(value);
  return true;
}

}  // namespace

struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

NitroTextLanguageDetector::NitroTextLanguageDetector() : HybridObject(TAG) {}
NitroTextLanguageDetector::~NitroTextLanguageDetector() = default;

void NitroTextLanguageDetector::assertLoaded() {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextLanguageDetector::assertLoadedUnderLock() {
  switch (state_) {
    case State::Loaded: return;
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "the model is being loaded");
    case State::Unloading:
      throw TextException(TextErrorCode::UnloadInFlight, "an unload is still in progress");
    case State::Idle:
      throw TextException(TextErrorCode::NotLoaded, "the detector needs a loaded model");
  }
}

std::shared_ptr<Promise<void>> NitroTextLanguageDetector::load(const LanguageDetectorConfig& config) {
  LoadClaim claim(mutex_, state_);

  size_t minLength = kDefaultMinLength;
  if (config.minLength.has_value() && !toCount(config.minLength.value(), minLength)) {
    throw TextException(TextErrorCode::ConfigInvalid, "minLength must be a non-negative integer");
  }

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextLanguageDetector>(shared_from_this()),
                                   path = config.model, minLength]() mutable {
    auto detector = std::unique_ptr<FasttextLidAdapter>();
    std::string digest;
    try {
      // The digest covers the bytes that were parsed, so it identifies the
      // model in a result envelope without a second read (P2-gaps §7.0).
      const std::string bytes = readModelBytes(path);
      digest = sha256Hex(bytes);
      detector = FasttextLidAdapter::create(bytes);
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    std::unique_lock lock(self->mutex_);
    self->detector_ = std::move(detector);
    self->minLength_ = minLength;
    self->modelDigest_ = std::move(digest);
    self->state_ = State::Loaded;
  });
  claim.release();
  return task;
}

bool NitroTextLanguageDetector::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<LanguageDetectionResponse>> NitroTextLanguageDetector::detect(
    const std::string& text, const std::optional<DetectOptions>& options) {
  size_t topK = 3;
  {
    std::unique_lock lock(mutex_);
    assertLoadedUnderLock();
    // `toCount` accepts 0, which is meaningful for minLength but not for topK.
    if (options.has_value() && options->topK.has_value() &&
        (!toCount(options->topK.value(), topK) || topK == 0)) {
      throw TextException(TextErrorCode::ConfigInvalid, "topK must be a positive integer");
    }
  }

  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

  return ::nitro::onnx::text::spawnAdmitted<Promise<LanguageDetectionResponse>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextLanguageDetector>(shared_from_this()), text, topK]() mutable {
        RunGuard guard{self->inFlight_};
        if (validateUtf8(text) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        // Scalar interface: an empty or whitespace-only input is EMPTY_TEXT, not
        // a low-confidence guess (design §8.11).
        if (text.empty() || isWhitespaceOnly(text)) {
          throw TextException(TextErrorCode::EmptyText, "detect() needs some text");
        }

        // Visible characters, not code points: `minLength` asks whether the input
        // is long enough to judge, and a user counts characters (P2-gaps §7.2).
        const int64_t length = graphemeCount(text);
        std::unique_lock lock(self->mutex_);
        self->assertLoadedUnderLock();
        if (self->detector_ == nullptr) {
          return LanguageDetectionResponse{};
        }
        const std::vector<LanguagePrediction> predictions = self->detector_->predict(text, topK);
        const bool tooShort = self->minLength_ > 0 && length < static_cast<int64_t>(self->minLength_);

        LanguageDetectionResponse response;
        response.results.reserve(predictions.size());
        for (const auto& prediction : predictions) {
          LanguageDetectionResult result;
          result.code = prediction.code;
          // The score stays the model probability; only `lowConfidence` says
          // anything about the input (design §8.9).
          result.score = prediction.score;
          result.lowConfidence = tooShort || prediction.code == "und";
          response.results.push_back(std::move(result));
        }
        return response;
      });
}

std::shared_ptr<Promise<SentenceLanguageResult>> NitroTextLanguageDetector::detectSentences(
    const std::string& text, const std::vector<SentenceSpan>& segments,
    const std::optional<SentenceDetectOptions>& options) {
  size_t override = 0;
  const bool hasOverride = options.has_value() && options->minLength.has_value();
  std::vector<SentenceSpanIn> spans;
  {
    std::unique_lock lock(mutex_);
    assertLoadedUnderLock();
    if (hasOverride && !toCount(options->minLength.value(), override)) {
      throw TextException(TextErrorCode::ConfigInvalid, "minLength must be a non-negative integer");
    }
    // Argument shape is a synchronous failure, like topK: a non-integer offset
    // is a caller bug, not a property of the text.
    spans.reserve(segments.size());
    for (size_t i = 0; i < segments.size(); i++) {
      SentenceSpanIn span;
      if (!toOffset(segments[i].start, span.start) || !toOffset(segments[i].end, span.end)) {
        throw TextException(TextErrorCode::InvalidInput,
                            "segments[" + std::to_string(i) + "] must hold integer offsets");
      }
      spans.push_back(span);
    }
  }

  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

  return ::nitro::onnx::text::spawnAdmitted<Promise<SentenceLanguageResult>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextLanguageDetector>(shared_from_this()), text,
             spans = std::move(spans), hasOverride, override]() mutable {
        RunGuard guard{self->inFlight_};
        if (validateUtf8(text) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        // Empty text is legal here: the caller may hand over text that
        // segmented into nothing, and the span check below is what rejects a
        // segment that does not fit. Spans must land on code point boundaries,
        // so `sentence.text` is exactly `text.slice(start, end)`.
        const SpanCheck check = checkSentenceSpans(spans, text);
        if (check.error != SpanCheckError::Ok) {
          throw TextException(TextErrorCode::InvalidInput, check.detail());
        }

        std::unique_lock lock(self->mutex_);
        self->assertLoadedUnderLock();
        const size_t minLength = hasOverride ? override : self->minLength_;

        SentenceLanguageResult result;
        result.provenance.modelArtifactDigest = self->modelDigest_;
        result.provenance.minLength = static_cast<double>(minLength);
        result.provenance.graphemeRevision = kGraphemeRevision;
        result.provenance.algorithm = "lid-v1";
        result.sentences.reserve(spans.size());

        // One UTF-16 unit index for the whole text: slicing S spans is O(T + S)
        // rather than O(S × T), and the index is built from validated text, so
        // every span boundary is an exact unit index.
        const Utf16ByteIndex units(text);

        for (const SentenceSpanIn& span : spans) {
          SentenceLanguage sentence;
          sentence.start = static_cast<double>(span.start);
          sentence.end = static_cast<double>(span.end);
          sentence.text = std::string(units.slice(span.start, span.end));

          // The gate is the only case where the model does not run. Everything
          // past it gets an attempt, and an attempt that returns no label says
          // so through `status` instead of hiding behind the same null
          // (P2-gaps §7.3). A label that is merely unmapped still travels as
          // `und` with its score.
          const int64_t clusters = graphemeCount(sentence.text);
          if (minLength > 0 && clusters < static_cast<int64_t>(minLength)) {
            sentence.status = SentenceLanguageStatus::BELOW_MIN_LENGTH;
            sentence.language = noString();
            sentence.confidence = noNumber();
          } else {
            // fastText drops every out-of-vocabulary token, so text with no
            // known word or subword legitimately yields no prediction.
            const std::vector<LanguagePrediction> predictions = self->detector_->predict(sentence.text, 1);
            if (predictions.empty()) {
              sentence.status = SentenceLanguageStatus::NO_PREDICTION;
              sentence.language = noString();
              sentence.confidence = noNumber();
            } else {
              sentence.status = SentenceLanguageStatus::PREDICTED;
              sentence.language = NullableString(std::variant<nitro::NullType, std::string>(predictions[0].code));
              sentence.confidence = NullableNumber(std::variant<nitro::NullType, double>(predictions[0].score));
            }
          }
          result.sentences.push_back(std::move(sentence));
        }
        return result;
      });
}

std::shared_ptr<Promise<void>> NitroTextLanguageDetector::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextLanguageDetector>(shared_from_this())]() mutable {
        {
          std::unique_lock lock(self->mutex_);
          self->detector_.reset();
          self->modelDigest_.clear();
        }
        ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
      });
  claim.release();
  return task;
}

}  // namespace margelo::nitro::onnx::text
