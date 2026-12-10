#include "NitroTextKeywordExtractor.hpp"

#include <cmath>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "keyword/KeywordEngine.hpp"
#include "keyword/Stopwords.hpp"
#include "platform/ModelBytes.hpp"

#ifndef NITRO_ONNX_TEXT_HAS_TEXTRANK
#define NITRO_ONNX_TEXT_HAS_TEXTRANK 1
#endif

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::KeywordCandidate;
using ::nitro::onnx::text::KeywordOptions;
using ::nitro::onnx::text::OffsetMapStatus;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::builtinStopwords;
using ::nitro::onnx::text::parseStopwords;
using ::nitro::onnx::text::platform::readModelBytes;

bool isWhitespaceOnly(const std::string& text) {
  for (char c : text) {
    if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') return false;
  }
  return true;
}

size_t resolveTopK(const std::optional<double>& value, TextErrorCode invalidCode) {
  if (!value.has_value()) return 10;
  const double raw = value.value();
  if (!std::isfinite(raw) || raw < 0 || raw != std::floor(raw) ||
      raw > 9007199254740991.0) {
    throw TextException(invalidCode, "topK must be a non-negative integer");
  }
  return static_cast<size_t>(raw);
}

Keyword toKeyword(const KeywordCandidate& candidate) {
  return Keyword{candidate.keyword,
                 candidate.score,
                 static_cast<double>(candidate.start),
                 static_cast<double>(candidate.end),
                 candidate.frequency,
                 candidate.tfidf ? KeywordSource::TF_IDF : KeywordSource::TEXTRANK};
}

std::vector<Keyword> toKeywords(const std::vector<KeywordCandidate>& candidates) {
  std::vector<Keyword> out;
  out.reserve(candidates.size());
  for (const auto& candidate : candidates) out.push_back(toKeyword(candidate));
  return out;
}

}  // namespace

NitroTextKeywordExtractor::NitroTextKeywordExtractor() : HybridObject(TAG) {}
NitroTextKeywordExtractor::~NitroTextKeywordExtractor() = default;

void NitroTextKeywordExtractor::assertLoaded() const {
  if (state_ == State::Idle) {
    throw TextException(TextErrorCode::NotLoaded, "the object is not loaded");
  }
  if (state_ == State::Loading || state_ == State::Unloading) {
    throw TextException(TextErrorCode::RunInProgress, "the object is being (un)loaded");
  }
}

std::shared_ptr<Promise<void>> NitroTextKeywordExtractor::load(const KeywordConfig& config) {
  const size_t topK = resolveTopK(config.topK, TextErrorCode::ConfigInvalid);
  std::unordered_set<std::string> stopwords;
  bool customTable = false;
  std::string stopwordBytes;
  if (config.stopwords.has_value()) {
    customTable = true;
    stopwordBytes = readModelBytes(config.stopwords.value());
  }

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
    state_ = State::Loading;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextKeywordExtractor>(
                                  shared_from_this()),
                              topK, stopwords = std::move(stopwords), customTable,
                              stopwordBytes = std::move(stopwordBytes),
                              language = config.language.value_or("")]() mutable {
    try {
      if (customTable) {
        if (!parseStopwords(stopwordBytes, stopwords)) {
          throw TextException(TextErrorCode::ModelLoadFailed,
                              "stopword table is not valid UTF-8");
        }
      } else {
        stopwords = builtinStopwords();
      }

      std::unique_lock lock(self->mutex_);
      self->topK_ = topK;
      self->stopwords_ = std::move(stopwords);
      self->language_ = std::move(language);
      self->state_ = State::Loaded;
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->stopwords_.clear();
      self->state_ = State::Idle;
      throw;
    }
  });
}

bool NitroTextKeywordExtractor::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<Keyword>>> NitroTextKeywordExtractor::extract(
    const std::string& text) {
  return Promise<std::vector<Keyword>>::async(
      [self = std::dynamic_pointer_cast<NitroTextKeywordExtractor>(shared_from_this()), text]() mutable {
        if (::nitro::onnx::text::validateUtf8(text) != OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput,
                              "text is not well-formed UTF-8");
        }
        if (text.empty() || isWhitespaceOnly(text)) {
          throw TextException(TextErrorCode::EmptyText, "extract() needs some text");
        }

        std::unique_lock lock(self->mutex_);
        self->assertLoaded();
        if (self->topK_ == 0) return std::vector<Keyword>{};
#if !NITRO_ONNX_TEXT_HAS_TEXTRANK
        throw TextException(TextErrorCode::FeatureUnavailable,
                            "TEXTRANK is not compiled in");
#else
        KeywordOptions options;
        options.topK = self->topK_;
        options.stopwords = &self->stopwords_;
        return toKeywords(::nitro::onnx::text::extractKeywords(text, options));
#endif
      });
}

std::shared_ptr<Promise<std::vector<std::vector<Keyword>>>>
NitroTextKeywordExtractor::extractMany(const std::vector<std::string>& documents) {
  return Promise<std::vector<std::vector<Keyword>>>::async(
      [self = std::dynamic_pointer_cast<NitroTextKeywordExtractor>(shared_from_this()), documents]() mutable {
        for (const auto& document : documents) {
          if (::nitro::onnx::text::validateUtf8(document) != OffsetMapStatus::Ok) {
            throw TextException(TextErrorCode::InvalidUnicodeInput,
                                "a document is not well-formed UTF-8");
          }
        }

        std::unique_lock lock(self->mutex_);
        self->assertLoaded();
        if (documents.empty()) return std::vector<std::vector<Keyword>>{};
        if (self->topK_ == 0) return std::vector<std::vector<Keyword>>(documents.size());

        KeywordOptions options;
        options.topK = self->topK_;
        options.stopwords = &self->stopwords_;
        const auto batch = ::nitro::onnx::text::extractKeywordsBatch(documents, options);
        std::vector<std::vector<Keyword>> out;
        out.reserve(batch.size());
        for (const auto& document : batch) out.push_back(toKeywords(document));
        return out;
      });
}

std::shared_ptr<Promise<void>> NitroTextKeywordExtractor::unload() {
  std::unique_lock lock(mutex_);
  if (state_ == State::Loading) {
    throw TextException(TextErrorCode::UnloadInFlight, "a load is still in progress");
  }
  if (state_ == State::Idle) {
    return Promise<void>::resolved();
  }
  stopwords_.clear();
  language_.clear();
  state_ = State::Idle;
  return Promise<void>::resolved();
}

}  // namespace margelo::nitro::onnx::text
