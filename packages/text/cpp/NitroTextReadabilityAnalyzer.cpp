#include "NitroTextReadabilityAnalyzer.hpp"

#include <exception>
#include <unordered_map>
#include <utility>
#include <variant>

#include <NitroModules/Promise.hpp>
#include <utf8proc.h>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "base/sentence_break.hpp"
#include "base/utf8_offset.hpp"
#include "base/word_splitter.hpp"
#include "jieba/jieba_config.hpp"
#include "platform/ModelBytes.hpp"
#include "readability/readability_metrics.hpp"

#ifndef NITRO_ONNX_TEXT_HAS_JIEBA
#define NITRO_ONNX_TEXT_HAS_JIEBA 0
#endif
#ifndef NITRO_ONNX_TEXT_HAS_FASTTEXT
#define NITRO_ONNX_TEXT_HAS_FASTTEXT 0
#endif

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::AbbreviationDictionary;
using ::nitro::onnx::text::JiebaLoadPaths;
using ::nitro::onnx::text::resolveJiebaPaths;
using ::nitro::onnx::text::AbbreviationParseStatus;
using ::nitro::onnx::text::JiebaResult;
using ::nitro::onnx::text::JiebaSegmenter;
using ::nitro::onnx::text::JiebaStatus;
using ::nitro::onnx::text::OffsetMapStatus;
using ::nitro::onnx::text::ReadabilityCounts;
using ::nitro::onnx::text::ReadabilityTextLanguage;
using ::nitro::onnx::text::SentenceBreakOptions;
using ::nitro::onnx::text::SyllableCounter;
using ::nitro::onnx::text::SyllableDictionaryStatus;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::platform::readModelBytes;
using ::nitro::onnx::text::platform::resolveModelPath;

bool isWhitespaceOnly(const std::string& text) {
  for (char c : text) {
    if (c != ' ' && c != '\t' && c != '\n' && c != '\r' && c != '\f' && c != '\v') return false;
  }
  return true;
}

bool hasWordCharacter(const std::string& text) {
  size_t byte = 0;
  while (byte < text.size()) {
    utf8proc_int32_t cp = 0;
    const auto read = utf8proc_iterate(
        reinterpret_cast<const utf8proc_uint8_t*>(text.data() + byte),
        static_cast<utf8proc_ssize_t>(text.size() - byte), &cp);
    if (read < 0) return false;
    const auto category = utf8proc_category(cp);
    const bool word = category == UTF8PROC_CATEGORY_LU || category == UTF8PROC_CATEGORY_LL ||
                      category == UTF8PROC_CATEGORY_LT || category == UTF8PROC_CATEGORY_LM ||
                      category == UTF8PROC_CATEGORY_LO || category == UTF8PROC_CATEGORY_ND ||
                      category == UTF8PROC_CATEGORY_NL || category == UTF8PROC_CATEGORY_NO;
    if (word) return true;
    byte += static_cast<size_t>(read);
  }
  return false;
}

ReadabilityUnit unitFor(const std::string& unit) {
  if (unit == "characters") return ReadabilityUnit::CHARACTERS;
  if (unit == "words") return ReadabilityUnit::WORDS;
  if (unit == "sentences") return ReadabilityUnit::SENTENCES;
  if (unit == "score") return ReadabilityUnit::SCORE;
  if (unit == "grade") return ReadabilityUnit::GRADE;
  return ReadabilityUnit::SYLLABLES;
}

using MetricValue = std::optional<std::variant<nitro::NullType, double>>;

MetricValue toMetricValue(const std::optional<double>& value) {
  // The generated optional maps to JS `undefined`; `null` is the variant arm.
  if (!value.has_value()) {
    return MetricValue(std::variant<nitro::NullType, double>(nitro::null));
  }
  return MetricValue(std::variant<nitro::NullType, double>(value.value()));
}

ReadabilityReport toReport(const ::nitro::onnx::text::ReadabilityMetrics& metrics) {
  std::unordered_map<std::string, ReadabilityMetric> converted;
  converted.reserve(metrics.size());
  for (const auto& entry : metrics) {
    converted.emplace(entry.first, ReadabilityMetric{toMetricValue(entry.second.value),
                                                    unitFor(entry.second.unit)});
  }
  return ReadabilityReport{std::move(converted)};
}

}  // namespace

struct RunGuard {
  std::atomic<int>& counter;
  ~RunGuard() { counter.fetch_sub(1); }
};

NitroTextReadabilityAnalyzer::NitroTextReadabilityAnalyzer() : HybridObject(TAG) {}
NitroTextReadabilityAnalyzer::~NitroTextReadabilityAnalyzer() = default;

void NitroTextReadabilityAnalyzer::assertLoaded() const {
  std::unique_lock lock(mutex_);
  assertLoadedUnderLock();
}

void NitroTextReadabilityAnalyzer::assertLoadedUnderLock() const {
  switch (state_) {
    case State::Loaded: return;
    case State::Loading:
      throw TextException(TextErrorCode::LoadInProgress, "the object is being loaded");
    case State::Unloading:
      throw TextException(TextErrorCode::UnloadInFlight, "an unload is still in progress");
    case State::Idle:
      throw TextException(TextErrorCode::NotLoaded, "analyze() needs a loaded object");
  }
}

std::shared_ptr<Promise<void>> NitroTextReadabilityAnalyzer::load(
    const ReadabilityConfig& config) {
  // No "jieba requires jieba" check here any more: without a configured
  // dictionary the packaged dict-jieba unit is the default. Whether either one
  // exists is settled on the worker, where the rest of the file IO already runs.
  LoadClaim claim(mutex_, state_);

  const bool jiebaRequested =
      config.wordSegmentation.has_value() &&
      config.wordSegmentation.value() == ReadabilityWordSegmentation::JIEBA;

  if (config.language == ReadabilityLanguage::EN && jiebaRequested) {
    throw TextException(TextErrorCode::ConfigInvalid, "en only allows wordSegmentation none");
  }
#if !NITRO_ONNX_TEXT_HAS_JIEBA
  if (jiebaRequested) {
    throw TextException(TextErrorCode::FeatureUnavailable, "JIEBA is not compiled in");
  }
#endif
#if !NITRO_ONNX_TEXT_HAS_FASTTEXT
  if (config.language == ReadabilityLanguage::AUTO) {
    throw TextException(TextErrorCode::FeatureUnavailable, "FASTTEXT is not compiled in");
  }
#else
  if (config.language == ReadabilityLanguage::AUTO && !config.lid.has_value()) {
    throw TextException(TextErrorCode::ModelLoadFailed, "language auto requires lid");
  }
#endif

  auto task = Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextReadabilityAnalyzer>(
                                   shared_from_this()),
                                   language = config.language, jiebaRequested,
                                   jiebaConfig = config.jieba, syllableConfig = config.syllableDictionary,
                                   lidConfig = config.lid]() mutable {
    auto jieba = std::unique_ptr<JiebaSegmenter>();
    auto lid = std::unique_ptr<::nitro::onnx::text::FasttextLidAdapter>();
    SyllableCounter syllables;
    AbbreviationDictionary abbreviations;
    try {
      if (jiebaRequested) {
        const JiebaLoadPaths paths = resolveJiebaPaths(jiebaConfig, "wordSegmentation jieba");
        jieba = std::make_unique<JiebaSegmenter>();
        const JiebaResult loaded = jieba->load(paths.dict, paths.hmm, paths.userDict);
        if (loaded.status != JiebaStatus::Ok) {
          throw TextException(TextErrorCode::ModelLoadFailed,
                              "jieba dictionaries could not be loaded");
        }
      }
      if (language == ReadabilityLanguage::AUTO && lidConfig.has_value()) {
        lid = ::nitro::onnx::text::FasttextLidAdapter::create(readModelBytes(lidConfig.value()));
      }
      if (language != ReadabilityLanguage::ZH) {
        abbreviations = AbbreviationDictionary::builtinEnglish();
      }
      if (syllableConfig.has_value() && language != ReadabilityLanguage::ZH) {
        const auto status = syllables.loadDictionary(readModelBytes(syllableConfig.value()));
        if (status != SyllableDictionaryStatus::Ok) {
          throw TextException(TextErrorCode::ModelLoadFailed,
                              "syllable dictionary could not be loaded (status " +
                                  std::to_string(static_cast<int>(status)) + ")");
        }
      }

      std::unique_lock lock(self->mutex_);
      self->language_ = language;
      self->useJieba_ = jiebaRequested;
      self->abbreviations_ = std::move(abbreviations);
      self->syllables_ = std::move(syllables);
      self->jieba_ = std::move(jieba);
      self->lid_ = std::move(lid);
      self->state_ = State::Loaded;
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->jieba_.reset();
      self->lid_.reset();
      self->state_ = State::Idle;
      throw;
    }
  });
  claim.release();
  return task;
}

bool NitroTextReadabilityAnalyzer::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<ReadabilityReport>> NitroTextReadabilityAnalyzer::analyze(
    const std::string& text) {
  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};

  return ::nitro::onnx::text::spawnAdmitted<Promise<ReadabilityReport>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextReadabilityAnalyzer>(shared_from_this()), text]() mutable {
        RunGuard guard{self->inFlight_};
        if (::nitro::onnx::text::validateUtf8(text) != OffsetMapStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput,
                              "text is not well-formed UTF-8");
        }
        if (text.empty() || isWhitespaceOnly(text)) {
          throw TextException(TextErrorCode::EmptyText, "analyze() needs some text");
        }

        std::unique_lock lock(self->mutex_);
        self->assertLoadedUnderLock();

        ReadabilityLanguage language = self->language_;
        bool lowConfidence = false;
        if (language == ReadabilityLanguage::AUTO) {
          language = ReadabilityLanguage::ZH;  // the fixed low-confidence table
          lowConfidence = true;
          if (self->lid_ != nullptr) {
            const auto predictions = self->lid_->predict(text, 1);
            if (!predictions.empty()) {
              const auto& top = predictions.front();
              if (top.code == "en") {
                language = ReadabilityLanguage::EN;
                lowConfidence = false;
              } else if (top.code == "zh") {
                language = ReadabilityLanguage::ZH;
                lowConfidence = false;
              }
            }
          }
        }

        const bool english = language == ReadabilityLanguage::EN;
        ReadabilityCounts counts;
        counts.language = english ? ReadabilityTextLanguage::English
                                  : ReadabilityTextLanguage::Chinese;
        counts.hasSyllables = english;

        if (english) {
          const auto words = ::nitro::onnx::text::splitWords(text);
          if (words.status != ::nitro::onnx::text::WordSplitStatus::Ok) {
            throw TextException(TextErrorCode::InvalidUnicodeInput,
                                "text is not well-formed UTF-8");
          }
          counts.hasWords = true;
          counts.words.reserve(words.tokens.size());
          for (const auto& token : words.tokens) counts.words.push_back(token.text);
        } else if (!lowConfidence && self->useJieba_ && self->jieba_ != nullptr) {
          const auto segmented = self->jieba_->segment(text, true);
          if (segmented.status == JiebaStatus::InvalidUtf8Input ||
              segmented.status == JiebaStatus::OffsetMismatch) {
            throw TextException(TextErrorCode::InvalidUnicodeInput,
                                "text is not well-formed UTF-8");
          }
          if (segmented.status != JiebaStatus::Ok) {
            throw TextException(TextErrorCode::InferenceFailed, "jieba segmentation failed");
          }
          for (const auto& token : segmented.tokens) {
            if (hasWordCharacter(token.text)) counts.words.push_back(token.text);
          }
          counts.hasWords = true;
        }

        SentenceBreakOptions options;
        if (english && !lowConfidence) options.abbreviations = &self->abbreviations_;
        const auto sentences = ::nitro::onnx::text::splitSentences(text, options);
        if (sentences.status != ::nitro::onnx::text::SentenceBreakStatus::Ok) {
          throw TextException(TextErrorCode::InvalidUnicodeInput,
                              "text is not well-formed UTF-8");
        }
        counts.sentenceCount = static_cast<int32_t>(sentences.spans.size());

        return toReport(
            ::nitro::onnx::text::computeReadability(text, counts, self->syllables_));
      });
}

std::shared_ptr<Promise<void>> NitroTextReadabilityAnalyzer::unload() {
  if (!::nitro::onnx::text::beginUnload(mutex_, state_, inFlight_)) {
    return Promise<void>::resolved();
  }
  {
    std::unique_lock lock(mutex_);
    jieba_.reset();
    lid_.reset();
    abbreviations_ = AbbreviationDictionary();
  }
  ::nitro::onnx::text::finishUnload(mutex_, state_);
  return Promise<void>::resolved();
}

}  // namespace margelo::nitro::onnx::text
