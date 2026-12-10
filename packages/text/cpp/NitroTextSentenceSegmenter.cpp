#include "NitroTextSentenceSegmenter.hpp"

#include <exception>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "TextErrors.hpp"
#include "base/sentence_break.hpp"
#include "platform/ModelBytes.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::AbbreviationDictionary;
using ::nitro::onnx::text::AbbreviationParseStatus;
using ::nitro::onnx::text::SentenceBreakOptions;
using ::nitro::onnx::text::SentenceBreakStatus;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::platform::readModelBytes;

std::string parseStatusDetail(AbbreviationParseStatus status, size_t line) {
  switch (status) {
    case AbbreviationParseStatus::InvalidUtf8: return "abbreviation table is not valid UTF-8";
    case AbbreviationParseStatus::EmptyTable: return "abbreviation table has no entries";
    case AbbreviationParseStatus::InvalidColumnCount:
      return "abbreviation table line " + std::to_string(line) + " has an invalid column count";
    case AbbreviationParseStatus::InvalidAction:
      return "abbreviation table line " + std::to_string(line) +
             " must use suppress or allow";
    case AbbreviationParseStatus::DuplicateEntry:
      return "abbreviation table line " + std::to_string(line) + " duplicates an entry";
    case AbbreviationParseStatus::ContradictoryEntry:
      return "abbreviation table line " + std::to_string(line) +
             " contradicts an earlier entry for the same scope";
    case AbbreviationParseStatus::Ok: break;
  }
  return "abbreviation table is invalid";
}

}  // namespace

NitroTextSentenceSegmenter::NitroTextSentenceSegmenter() : HybridObject(TAG) {}
NitroTextSentenceSegmenter::~NitroTextSentenceSegmenter() = default;

void NitroTextSentenceSegmenter::assertLoaded() const {
  if (state_ == State::Idle) {
    throw TextException(TextErrorCode::NotLoaded, "segment() needs a loaded object");
  }
  if (state_ == State::Loading) {
    throw TextException(TextErrorCode::LoadInProgress, "a load is still in progress");
  }
  if (state_ == State::Unloading) {
    throw TextException(TextErrorCode::UnloadInFlight, "an unload is still in progress");
  }
}

std::shared_ptr<Promise<void>> NitroTextSentenceSegmenter::load(
    const SentenceSegmenterConfig& config) {
  std::string language = config.language;
  const AbbreviationsMode mode = config.mode.value_or(AbbreviationsMode::BUILTIN);
  std::optional<ModelPath> table = config.table;

  if (language.empty()) {
    throw TextException(TextErrorCode::ConfigInvalid, "language must not be empty");
  }
  if (mode == AbbreviationsMode::CUSTOM && !table.has_value()) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "mode custom requires an abbreviation table");
  }
  if (mode != AbbreviationsMode::CUSTOM && table.has_value()) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "an abbreviation table is only valid with mode custom");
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

  return Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextSentenceSegmenter>(shared_from_this()), language,
       mode, table]() mutable {
        AbbreviationDictionary dictionary;
        try {
          if (mode == AbbreviationsMode::CUSTOM) {
            const std::string bytes = readModelBytes(table.value());
            size_t errorLine = 0;
            const auto status = AbbreviationDictionary::parse(bytes, dictionary, errorLine);
            if (status != AbbreviationParseStatus::Ok) {
              throw TextException(TextErrorCode::ModelLoadFailed,
                                  parseStatusDetail(status, errorLine));
            }
          } else if (mode == AbbreviationsMode::BUILTIN) {
            dictionary = AbbreviationDictionary::builtinEnglish();
          }
          // AbbreviationsMode::OFF leaves the dictionary empty, matching P0 v7.3.

          std::unique_lock lock(self->mutex_);
          self->abbreviations_ = std::move(dictionary);
          self->language_ = std::move(language);
          self->state_ = State::Loaded;
        } catch (...) {
          std::unique_lock lock(self->mutex_);
          self->abbreviations_ = AbbreviationDictionary();
          self->state_ = State::Idle;
          throw;
        }
      });
}

bool NitroTextSentenceSegmenter::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::shared_ptr<Promise<std::vector<std::vector<SentenceSpan>>>>
NitroTextSentenceSegmenter::segment(const std::vector<std::string>& texts) {
  std::vector<std::vector<SentenceSpan>> result;
  result.reserve(texts.size());

  std::unique_lock lock(mutex_);
  assertLoaded();

  for (const std::string& text : texts) {
    SentenceBreakOptions options;
    options.abbreviations = &abbreviations_;
    options.language = language_;
    const auto broken = ::nitro::onnx::text::splitSentences(text, options);
    if (broken.status == SentenceBreakStatus::InvalidUtf8) {
      throw TextException(TextErrorCode::InvalidUnicodeInput,
                          "input is not valid UTF-8 at byte " +
                              std::to_string(broken.errorByte));
    }
    if (broken.status == SentenceBreakStatus::OffsetOverflow) {
      throw TextException(TextErrorCode::InputTooLong, "input exceeds the UTF-16 offset range");
    }
    std::vector<SentenceSpan> spans;
    spans.reserve(broken.spans.size());
    for (const auto& span : broken.spans) {
      spans.push_back(SentenceSpan{static_cast<double>(span.start),
                                   static_cast<double>(span.end)});
    }
    result.push_back(std::move(spans));
  }
  return Promise<std::vector<std::vector<SentenceSpan>>>::resolved(std::move(result));
}

std::vector<std::string> NitroTextSentenceSegmenter::availableBuiltinLanguages() {
  return ::nitro::onnx::text::availableBuiltinLanguages();
}

std::shared_ptr<Promise<void>> NitroTextSentenceSegmenter::unload() {
  std::unique_lock lock(mutex_);
  if (state_ == State::Loading) {
    throw TextException(TextErrorCode::UnloadInFlight, "a load is still in progress");
  }
  if (state_ == State::Idle) {
    return Promise<void>::resolved();
  }
  state_ = State::Idle;
  abbreviations_ = AbbreviationDictionary();
  language_.clear();
  return Promise<void>::resolved();
}

}  // namespace margelo::nitro::onnx::text
