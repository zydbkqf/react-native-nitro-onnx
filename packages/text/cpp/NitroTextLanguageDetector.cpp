#include "NitroTextLanguageDetector.hpp"

#include <cmath>
#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "lid/fasttext_lid_adapter.hpp"
#include "platform/ModelBytes.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::FasttextLidAdapter;
using ::nitro::onnx::text::LanguagePrediction;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::platform::readModelBytes;

// Code point length, not UTF-16 units: `minLength` is specified that way
// (design §8.9), and a surrogate pair must count once.
size_t countCodePoints(const std::string& text) {
  size_t count = 0;
  size_t index = 0;
  while (index < text.size()) {
    const unsigned char lead = static_cast<unsigned char>(text[index]);
    if (lead >= 0xF0) {
      index += 4;
    } else if (lead >= 0xE0) {
      index += 3;
    } else if (lead >= 0xC0) {
      index += 2;
    } else {
      index += 1;
    }
    count++;
  }
  return count;
}

bool isWhitespaceOnly(const std::string& text) {
  for (char character : text) {
    if (character != ' ' && character != '\t' && character != '\n' && character != '\r') {
      return false;
    }
  }
  return true;
}

}  // namespace

NitroTextLanguageDetector::NitroTextLanguageDetector() : HybridObject(TAG) {}
NitroTextLanguageDetector::~NitroTextLanguageDetector() = default;

void NitroTextLanguageDetector::assertLoaded() {
  if (state_ == State::Idle) {
    throw TextException(TextErrorCode::NotLoaded, "detect() needs a loaded model");
  }
  if (state_ == State::Loading || state_ == State::Unloading) {
    throw TextException(TextErrorCode::UnloadInFlight, "the model is being (un)loaded");
  }
}

std::shared_ptr<Promise<void>> NitroTextLanguageDetector::load(const LanguageDetectorConfig& config) {
  size_t minLength = 0;
  {
    std::unique_lock lock(mutex_);
    if (state_ == State::Loading) {
      throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
    }
    if (state_ == State::Loaded) {
      throw TextException(TextErrorCode::AlreadyLoaded, "already loaded");
    }
    if (state_ == State::Unloading) {
      throw TextException(TextErrorCode::LoadInProgress, "an unload is still in progress");
    }
    if (config.minLength.has_value()) {
      const double value = config.minLength.value();
      if (!std::isfinite(value) || value < 0 || value != static_cast<double>(static_cast<size_t>(value))) {
        throw TextException(TextErrorCode::ConfigInvalid, "minLength must be a non-negative integer");
      }
      minLength = static_cast<size_t>(value);
    }
    state_ = State::Loading;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextLanguageDetector>(shared_from_this()),
                               path = config.model, minLength]() mutable {
    auto detector = std::unique_ptr<FasttextLidAdapter>();
    try {
      detector = FasttextLidAdapter::create(readModelBytes(path));
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    std::unique_lock lock(self->mutex_);
    self->detector_ = std::move(detector);
    self->minLength_ = minLength;
    self->state_ = State::Loaded;
  });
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
    assertLoaded();
    if (options.has_value() && options->topK.has_value()) {
      const double value = options->topK.value();
      if (!std::isfinite(value) || value < 1 || value != static_cast<double>(static_cast<size_t>(value))) {
        throw TextException(TextErrorCode::ConfigInvalid, "topK must be a positive integer");
      }
      topK = static_cast<size_t>(value);
    }
  }

  return Promise<LanguageDetectionResponse>::async(
      [self = std::dynamic_pointer_cast<NitroTextLanguageDetector>(shared_from_this()), text, topK]() mutable {
        if (::nitro::onnx::text::validateUtf8(text) != ::nitro::onnx::text::OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        // Scalar interface: an empty or whitespace-only input is EMPTY_TEXT, not
        // a low-confidence guess (design §8.11).
        if (text.empty() || isWhitespaceOnly(text)) {
          throw TextException(TextErrorCode::EmptyText, "detect() needs some text");
        }

        const size_t length = countCodePoints(text);
        std::unique_lock lock(self->mutex_);
        self->assertLoaded();
        if (self->detector_ == nullptr) {
          return LanguageDetectionResponse{};
        }
        const std::vector<LanguagePrediction> predictions = self->detector_->predict(text, topK);
        const bool tooShort = self->minLength_ > 0 && length < self->minLength_;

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

std::shared_ptr<Promise<void>> NitroTextLanguageDetector::unload() {
  {
    std::unique_lock lock(mutex_);
    if (state_ == State::Idle) {
      return Promise<void>::async([]() {});
    }
    if (state_ == State::Loading) {
      throw TextException(TextErrorCode::UnloadInFlight, "a load is still in progress");
    }
    state_ = State::Unloading;
  }

  return Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextLanguageDetector>(shared_from_this())]() mutable {
        std::unique_lock lock(self->mutex_);
        self->detector_.reset();
        self->state_ = State::Idle;
      });
}

}  // namespace margelo::nitro::onnx::text
