#include "NitroTextLemmatizer.hpp"

#include <exception>
#include <string>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "base/utf8_offset.hpp"
#include "lemma/LemmaEngine.hpp"
#include "platform/ModelBytes.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::OffsetMapStatus;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::platform::readModelBytes;

}  // namespace

NitroTextLemmatizer::NitroTextLemmatizer() : HybridObject(TAG) {}
NitroTextLemmatizer::~NitroTextLemmatizer() = default;

std::shared_ptr<Promise<void>> NitroTextLemmatizer::load(const LemmatizerConfig& config) {
  // §5.3: no run-time language branch; an unsupported language is a config
  // error before any dictionary is read.
  if (config.language != "en") {
    throw TextException(TextErrorCode::ConfigInvalid, "v1 only supports language 'en'");
  }

  // State before I/O: ALREADY_LOADED must not depend on the path being readable.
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

  std::string bytes;
  try {
    bytes = readModelBytes(config.dictionary);
  } catch (...) {
    std::unique_lock lock(mutex_);
    state_ = State::Idle;
    throw;
  }

  return Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextLemmatizer>(shared_from_this()),
                               bytes = std::move(bytes)]() mutable {
    auto dictionary = std::make_shared<::nitro::onnx::text::LemmaDictionary>();
    try {
      const auto status = dictionary->load(bytes);
      switch (status) {
        case ::nitro::onnx::text::LemmaDictionaryStatus::Ok:
          break;
        case ::nitro::onnx::text::LemmaDictionaryStatus::InvalidUtf8:
          throw TextException(TextErrorCode::ModelLoadFailed, "the dictionary is not valid UTF-8");
        case ::nitro::onnx::text::LemmaDictionaryStatus::InvalidLine:
          throw TextException(TextErrorCode::ModelLoadFailed,
                              "the dictionary has a line without `word<TAB>lemma`");
        case ::nitro::onnx::text::LemmaDictionaryStatus::DuplicateEntry:
          throw TextException(TextErrorCode::ModelLoadFailed, "the dictionary repeats a word");
      }
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    std::unique_lock lock(self->mutex_);
    self->dictionary_ = std::move(dictionary);
    self->state_ = State::Loaded;
  });
}

bool NitroTextLemmatizer::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

// `null` is a state, not an omission: it says no dictionary is loaded, which is
// why it must not be flattened into a struct of empty strings (that would claim
// an identity nobody computed, P2-gaps §9.4).
// `::nitro` does not exist here - inside `margelo::nitro::onnx::text` the name
// `nitro` resolves to `margelo::nitro`, which is the namespace the generated
// spec's `nitro::NullType` refers to.
std::variant<nitro::NullType, LexiconIndexInfo> NitroTextLemmatizer::indexInfo() {
  std::shared_ptr<::nitro::onnx::text::LemmaDictionary> dictionary;
  {
    std::unique_lock lock(mutex_);
    dictionary = dictionary_;
  }
  if (dictionary == nullptr) return nitro::null;

  // The shared_ptr keeps this dictionary alive for the whole call, so a
  // concurrent unload() can drop the member without invalidating the read.
  const auto described = ::nitro::onnx::text::describeLemmaIndex(*dictionary);
  if (!described.has_value()) return nitro::null;

  LexiconIndexInfo info;
  info.normalizationOrder = described->normalizationOrder;
  info.unicodeVersion = described->unicodeVersion;
  info.lowercaseMappingDigest = described->lowercaseMappingDigest;
  info.dictionaryDigest = described->dictionaryDigest;
  info.indexRevision = described->indexRevision;
  return info;
}

std::shared_ptr<Promise<std::vector<LemmaToken>>> NitroTextLemmatizer::lemmatize(
    const std::string& text) {
  if (::nitro::onnx::text::validateUtf8(text) != OffsetMapStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }
  if (::nitro::onnx::text::isBlankText(text)) {
    throw TextException(TextErrorCode::EmptyText, "lemmatize() needs some text");
  }

  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};
  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<LemmaToken>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextLemmatizer>(shared_from_this()), text]() {
        ::nitro::onnx::text::SyncRunGuard guard{self->inFlight_};

        std::shared_ptr<::nitro::onnx::text::LemmaDictionary> dictionary;
        {
          std::unique_lock lock(self->mutex_);
          dictionary = self->dictionary_;
        }
        if (dictionary == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
        }

        const auto result = ::nitro::onnx::text::lemmatize(*dictionary, text);
        if (result.status == ::nitro::onnx::text::LemmaStatus::InvalidUtf8) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        if (result.status == ::nitro::onnx::text::LemmaStatus::OffsetOverflow) {
          throw TextException(TextErrorCode::InvalidInput, "the text is too long");
        }

        std::vector<LemmaToken> tokens;
        tokens.reserve(result.tokens.size());
        for (const auto& token : result.tokens) {
          LemmaToken out;
          out.text = token.text;
          out.lemma = token.lemma;
          out.start = static_cast<double>(token.start);
          out.end = static_cast<double>(token.end);
          switch (token.source) {
            case ::nitro::onnx::text::LemmaSource::Dict:
              out.source = LemmaSource::DICT;
              break;
            case ::nitro::onnx::text::LemmaSource::Rule:
              out.source = LemmaSource::RULE;
              break;
            case ::nitro::onnx::text::LemmaSource::Identity:
              out.source = LemmaSource::IDENTITY;
              break;
          }
          tokens.push_back(std::move(out));
        }
        return tokens;
      });
}

std::shared_ptr<Promise<void>> NitroTextLemmatizer::unload() {
  if (!::nitro::onnx::text::beginUnload(mutex_, state_, inFlight_)) {
    return Promise<void>::async([]() {});
  }
  return Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextLemmatizer>(shared_from_this())]() {
        {
          std::unique_lock lock(self->mutex_);
          self->dictionary_.reset();
        }
        ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
      });
}

}  // namespace margelo::nitro::onnx::text
