#include "NitroTextKeywordExtractor.hpp"

#include <cmath>

#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "assets/bundled_assets.hpp"
#include "base/utf8_offset.hpp"
#include "keyword/KeywordEngine.hpp"
#include "keyword/Stopwords.hpp"
#include "platform/ModelBytes.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::KeywordCandidate;
using ::nitro::onnx::text::KeywordOptions;
using ::nitro::onnx::text::OffsetMapStatus;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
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

// The packaged Chinese table, when this build ships one. Empty on a build
// without a bundle - desktop tests, or a host that brings its own dictionary
// tree - and the builtin table then stands alone, which is the pre-package
// behaviour. A unit the manifest promises but cannot be read throws instead of
// returning empty, so "no list" and "a broken list" stay distinguishable; that
// is the same rule the inflector applies to its headword list.
std::string readBundledZhStopwords() {
  if (!::nitro::onnx::text::assets::BundledAssets::declares(
          ::nitro::onnx::text::assets::kBundledZhStopwordsPath)) {
    return {};
  }

  ModelPath absolute;
  absolute.path = ::nitro::onnx::text::assets::BundledAssets::resolve(
      std::string(::nitro::onnx::text::assets::kBundledZhStopwordsPath));
  absolute.base = ModelPathBase::ABSOLUTE;
  return readModelBytes(absolute);
}

}  // namespace

struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

NitroTextKeywordExtractor::NitroTextKeywordExtractor() : HybridObject(TAG) {}
NitroTextKeywordExtractor::~NitroTextKeywordExtractor() = default;

void NitroTextKeywordExtractor::assertLoaded() const {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextKeywordExtractor::assertLoadedUnderLock() const {
  switch (state_) {
    case State::Loaded: return;
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "the object is being loaded");
    case State::Unloading:
      throw TextException(TextErrorCode::UnloadInFlight, "an unload is still in progress");
    case State::Idle:
      throw TextException(TextErrorCode::NotLoaded, "the object is not loaded");
  }
}

std::shared_ptr<Promise<void>> NitroTextKeywordExtractor::load(const KeywordConfig& config) {
  LoadClaim claim(mutex_, state_);

  // After the claim: a loaded extractor answers ALREADY_LOADED for any topK,
  // including one resolveTopK() would reject.
  const size_t topK = resolveTopK(config.topK, TextErrorCode::ConfigInvalid);
  std::unordered_set<std::string> stopwords;
  bool customTable = false;
  std::string stopwordBytes;

  if (config.stopwords.has_value()) {
    customTable = true;
    stopwordBytes = readModelBytes(config.stopwords.value());
  } else {
    stopwordBytes = readBundledZhStopwords();
  }

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextKeywordExtractor>(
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
        if (!stopwordBytes.empty()) {
          // Parsed into its own set first: parseStopwords() clears its output, so
          // handing it `stopwords` would replace the builtin table instead of
          // extending it - and the English half only lives there.
          std::unordered_set<std::string> packaged;
          if (!parseStopwords(stopwordBytes, packaged)) {
            throw TextException(TextErrorCode::ModelLoadFailed,
                                "the packaged Chinese stopword table is not valid UTF-8");
          }
          stopwords.insert(packaged.begin(), packaged.end());
        }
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
  claim.release();
  return task;
}

bool NitroTextKeywordExtractor::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<Keyword>>> NitroTextKeywordExtractor::extract(
    const std::string& text) {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<Keyword>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextKeywordExtractor>(shared_from_this()), text]() mutable {
        RunGuard guard{self->inFlight_};
        if (::nitro::onnx::text::validateUtf8(text) != OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput,
                              "text is not well-formed UTF-8");
        }
        if (text.empty() || isWhitespaceOnly(text)) {
          throw TextException(TextErrorCode::EmptyText, "extract() needs some text");
        }

        std::unique_lock lock(self->mutex_);
        self->assertLoadedUnderLock();
        if (self->topK_ == 0) return std::vector<Keyword>{};
        KeywordOptions options;
        options.topK = self->topK_;
        options.stopwords = &self->stopwords_;
        return toKeywords(::nitro::onnx::text::extractKeywords(text, options));
      });
}

std::shared_ptr<Promise<std::vector<std::vector<Keyword>>>>
NitroTextKeywordExtractor::extractMany(const std::vector<std::string>& documents) {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<std::vector<Keyword>>>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextKeywordExtractor>(shared_from_this()), documents]() mutable {
        RunGuard guard{self->inFlight_};
        for (const auto& document : documents) {
          if (::nitro::onnx::text::validateUtf8(document) != OffsetMapStatus::Ok) {
            throw TextException(TextErrorCode::InvalidUnicodeInput,
                                "a document is not well-formed UTF-8");
          }
        }

        std::unique_lock lock(self->mutex_);
        self->assertLoadedUnderLock();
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
  if (!::nitro::onnx::text::beginUnload(mutex_, state_, inFlight_)) {
    return Promise<void>::resolved();
  }
  {
    std::unique_lock lock(mutex_);
    stopwords_.clear();
    language_.clear();
  }
  ::nitro::onnx::text::finishUnload(mutex_, state_);
  return Promise<void>::resolved();
}

}  // namespace margelo::nitro::onnx::text
