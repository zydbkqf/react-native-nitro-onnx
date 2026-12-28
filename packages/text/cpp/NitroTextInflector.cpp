#include "NitroTextInflector.hpp"

#include <optional>
#include <string>
#include <utility>

#include <NitroModules/Promise.hpp>

#include "LoadState.hpp"
#include "RunAdmission.hpp"
#include "TextErrors.hpp"
#include "assets/bundled_assets.hpp"
#include "base/lemma_key.hpp"
#include "base/sha256.hpp"
#include "base/utf8_offset.hpp"
#include "base/word_splitter.hpp"
#include "morph/DicWordLexicon.hpp"
#include "morph/EnMorphRules.hpp"
#include "morph/MorphEngine.hpp"
#include "morph/UdFeatures.hpp"
#include "platform/ModelBytes.hpp"

namespace margelo::nitro::onnx::text {

namespace {

using ::nitro::onnx::text::LoadClaim;
using ::nitro::onnx::text::OffsetMapStatus;
using ::nitro::onnx::text::TextErrorCode;
using ::nitro::onnx::text::TextException;
using ::nitro::onnx::text::morph::DicWordLexicon;
using ::nitro::onnx::text::morph::MorphEngine;
using ::nitro::onnx::text::morph::ParadigmTable;
using ::nitro::onnx::text::morph::UdFeatureSet;
using ::nitro::onnx::text::platform::readModelBytes;

// `paradigm.bin` from the bundle, or the caller's path when one was passed. The
// bundled route goes through BundledAssets::resolve, which is also what records
// the unit as verified for capabilities(); reading the file directly would make
// the L3 state disagree with reality.
std::string readParadigmBytes(const std::optional<ModelPath>& overridePath) {
  if (overridePath.has_value()) return readModelBytes(*overridePath);

  ModelPath absolute;
  absolute.path = ::nitro::onnx::text::assets::BundledAssets::resolve(
      std::string(::nitro::onnx::text::assets::kBundledParadigmPath));
  absolute.base = ModelPathBase::ABSOLUTE;
  return readModelBytes(absolute);
}

// The headword list the tie-break consults, from the bundle and nowhere else.
//
// Two "no list" states, and they are not the same:
//   * the build ships no bundle, or its manifest was generated without the unit -
//     a desktop test host, or a host that builds its own dictionary tree. The
//     analyzer then answers exactly as it did before the list existed, which is
//     why this is data and not a required input. `indexInfo()` reports the
//     table-only combination in that case.
//   * the bundle declares the unit and the bytes are unusable - a broken package.
//     That throws instead of degrading: silently switching the tie-break would
//     change analysis answers with nothing in the identity to say so, which is
//     the failure mode this function exists to prevent. resolve() has already
//     recorded the unit as failed, so capabilities() names the same file.
//
// A caller cannot point the list elsewhere yet - there is one shipped list, and a
// second path would be a second identity to keep in sync with nothing gained.
std::string readLexiconBytes() {
  if (!::nitro::onnx::text::assets::BundledAssets::declares(
          ::nitro::onnx::text::assets::kHeadwordListPath)) {
    return {};
  }

  ModelPath absolute;
  absolute.path = ::nitro::onnx::text::assets::BundledAssets::resolve(
      std::string(::nitro::onnx::text::assets::kBundledSpellEnDicPath));
  absolute.base = ModelPathBase::ABSOLUTE;
  return readModelBytes(absolute);
}

UdFeatureSet toFeatureSet(const UdFeatures& features) {
  UdFeatureSet set;
  const auto add = [&set](const char* name, const std::optional<std::string>& value) {
    if (!value.has_value()) return;
    set.emplace_back(name, ::nitro::onnx::text::morph::canonicalFeatureValue(*value));
  };
  add("Animacy", features.Animacy);
  add("Aspect", features.Aspect);
  add("Case", features.Case);
  add("Definite", features.Definite);
  add("Degree", features.Degree);
  add("Gender", features.Gender);
  add("Mood", features.Mood);
  add("Number", features.Number);
  add("NumType", features.NumType);
  add("Person", features.Person);
  add("Polarity", features.Polarity);
  add("Poss", features.Poss);
  add("PronType", features.PronType);
  add("Reflex", features.Reflex);
  add("Tense", features.Tense);
  add("Variant", features.Variant);
  add("VerbForm", features.VerbForm);
  add("Voice", features.Voice);
  return set;
}

// The struct has no keyed map, so every feature name needs a field. A name with
// no field would be dropped silently - that is a contract break, not a caller
// error, so it throws rather than returning an analysis that hides a feature.
void setFeature(UdFeatures& out, const std::string& name, const std::string& value) {
  if (name == "Animacy") {
    out.Animacy = value;
  } else if (name == "Aspect") {
    out.Aspect = value;
  } else if (name == "Case") {
    out.Case = value;
  } else if (name == "Definite") {
    out.Definite = value;
  } else if (name == "Degree") {
    out.Degree = value;
  } else if (name == "Gender") {
    out.Gender = value;
  } else if (name == "Mood") {
    out.Mood = value;
  } else if (name == "Number") {
    out.Number = value;
  } else if (name == "NumType") {
    out.NumType = value;
  } else if (name == "Person") {
    out.Person = value;
  } else if (name == "Polarity") {
    out.Polarity = value;
  } else if (name == "Poss") {
    out.Poss = value;
  } else if (name == "PronType") {
    out.PronType = value;
  } else if (name == "Reflex") {
    out.Reflex = value;
  } else if (name == "Tense") {
    out.Tense = value;
  } else if (name == "Variant") {
    out.Variant = value;
  } else if (name == "VerbForm") {
    out.VerbForm = value;
  } else if (name == "Voice") {
    out.Voice = value;
  } else {
    throw TextException(TextErrorCode::FeatureUnavailable,
                        "the analysis carries a feature this build cannot represent: " + name);
  }
}

UdFeatures toUdFeatures(const std::vector<std::pair<std::string, std::string>>& features) {
  UdFeatures out;
  for (const auto& [name, value] : features) setFeature(out, name, value);
  return out;
}

// The engine speaks UD UPOS as text (it has no enum); the wire type is an enum.
// The three values it can produce are all it may produce, so anything else is a
// contract break and throws instead of being mapped to a plausible-looking tag.
UdUpos toUdUpos(const std::string& upos) {
  if (upos == "NOUN") return UdUpos::NOUN;
  if (upos == "VERB") return UdUpos::VERB;
  if (upos == "ADJ") return UdUpos::ADJ;
  throw TextException(TextErrorCode::FeatureUnavailable,
                      "the analysis carries a UPOS this build cannot represent: " + upos);
}

MorphAnalysis convertAnalysis(const ::nitro::onnx::text::morph::MorphAnalysis& analysis) {
  MorphAnalysis out;
  out.lemma = analysis.lemma;
  out.upos = toUdUpos(analysis.upos);
  out.features = toUdFeatures(analysis.features);
  out.source = analysis.fromDictionary ? MorphSource::DICT : MorphSource::RULE;
  return out;
}

ParadigmEntry convertParadigm(const ::nitro::onnx::text::morph::ParadigmEntry& entry) {
  ParadigmEntry out;
  out.pos = toUdUpos(entry.upos);
  out.basis = entry.fromDictionary ? MorphSource::DICT : MorphSource::RULE;
  out.forms.reserve(entry.forms.size());
  for (const auto& form : entry.forms) {
    ParadigmForm converted;
    converted.form = form.form;
    converted.features = toUdFeatures(form.features);
    converted.source = form.fromDictionary ? MorphSource::DICT : MorphSource::RULE;
    out.forms.push_back(std::move(converted));
  }
  return out;
}

}  // namespace

NitroTextInflector::NitroTextInflector() : HybridObject(TAG) {}
NitroTextInflector::~NitroTextInflector() = default;

std::shared_ptr<Promise<void>> NitroTextInflector::load(const InflectorConfig& config) {
  // State before I/O and before the config: a second load() on a loaded object is
  // ALREADY_LOADED even when the path it passes does not exist and the language it
  // passes is unsupported. Reading first would report a file error for a call that
  // should never have touched the filesystem, and every other text object answers
  // this question the same way.
  //
  // Both reads happen inside the claim, and the claim is what puts the state back
  // to Idle if either throws. That is the broken-package path: the bundle promises
  // a headword list it cannot produce, so the read throws before the Promise
  // exists. Reverting keeps load() retryable and isLoaded() honest - without it the
  // object would answer LOAD_IN_PROGRESS forever.
  LoadClaim claim(mutex_, state_);

  // §9.4: `en` is the only language with a shipped paradigm table. The value is
  // well-formed, so this is LANGUAGE_UNAVAILABLE, not a config typo.
  const std::string language = config.language.value_or("en");
  if (language != "en") {
    throw TextException(TextErrorCode::LanguageUnavailable,
                        "v1 ships a paradigm table for 'en' only, got '" + language + "'");
  }
  std::string bytes = readParadigmBytes(config.paradigm);
  // Read outside the async body on purpose: the list is 552 KB and both reads fail
  // the same way, so the caller learns about a missing bundle from load() instead
  // of from the analyses that silently lost their tie-break.
  std::string lexiconBytes = readLexiconBytes();

  // Scheduling is the third thing that can throw before the object is committed,
  // and the claim covers it: Promise::async() allocates, may start a worker thread,
  // and refuses the task outright once the shared pool is stopping
  // ("Cannot queue the given task - the ThreadPool has already been stopped!"), all
  // synchronously. Releasing the claim first would leave that throw with the state
  // stuck at Loading - the same wedge as an unguarded read, only rarer.
  std::shared_ptr<Promise<void>> task =
      Promise<void>::async([self = std::dynamic_pointer_cast<NitroTextInflector>(shared_from_this()),
                            bytes = std::move(bytes),
                            lexiconBytes = std::move(lexiconBytes)]() mutable {
    const std::string tableDigest = ::nitro::onnx::text::sha256Hex(bytes);
    const std::string lexiconDigest =
        lexiconBytes.empty() ? std::string() : ::nitro::onnx::text::sha256Hex(lexiconBytes);
    std::shared_ptr<const ::nitro::onnx::text::morph::WordLexicon> lexicon;
    if (!lexiconBytes.empty()) {
      lexicon = DicWordLexicon::fromDicBytes(lexiconBytes);
      if (lexicon == nullptr) {
        std::unique_lock lock(self->mutex_);
        self->state_ = State::Idle;
        // The packaged list is either usable or the packaging is broken; carrying
        // on would blame the rules for the data's silence.
        throw TextException(TextErrorCode::ConfigInvalid,
                            "dict/en/en_US.dic holds no headword; the packaged list is unusable");
      }
    }
    std::shared_ptr<const MorphEngine> engine;
    try {
      engine = std::make_shared<const MorphEngine>(ParadigmTable::parse(bytes, "dict/en/paradigm.bin"),
                                                   std::move(lexicon));
    } catch (...) {
      std::unique_lock lock(self->mutex_);
      self->state_ = State::Idle;
      throw;
    }

    // Both halves of the answer, one call: a table-only index and a table+list one
    // differ in `dictionaryDigest`, `indexRevision` and `headwordList` together,
    // and describeInflectorIndex() is where "the list was in use" is decided.
    const ::nitro::onnx::text::morph::InflectorIndexIdentity described =
        ::nitro::onnx::text::morph::describeInflectorIndex(tableDigest, lexiconDigest);
    LexiconIndexInfo index;
    index.normalizationOrder = described.normalizationOrder;
    index.unicodeVersion = described.unicodeVersion;
    index.lowercaseMappingDigest = described.lowercaseMappingDigest;
    index.dictionaryDigest = described.dictionaryDigest;
    index.indexRevision = described.indexRevision;
    index.headwordList = described.headwordList;

    std::unique_lock lock(self->mutex_);
    self->engine_ = std::move(engine);
    self->index_ = std::move(index);
    self->state_ = State::Loaded;
  });

  claim.release();
  return task;
}

bool NitroTextInflector::isLoaded() {
  std::unique_lock lock(mutex_);
  return state_ == State::Loaded;
}

std::variant<nitro::NullType, LexiconIndexInfo> NitroTextInflector::indexInfo() {
  std::unique_lock lock(mutex_);
  if (state_ != State::Loaded) return nitro::null;
  return index_;
}

std::shared_ptr<Promise<std::vector<MorphToken>>> NitroTextInflector::analyze(const std::string& text) {
  if (::nitro::onnx::text::validateUtf8(text) != OffsetMapStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
  }
  if (::nitro::onnx::text::isBlankText(text)) {
    throw TextException(TextErrorCode::EmptyText, "analyze() needs some text");
  }

  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};
  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<MorphToken>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextInflector>(shared_from_this()), text]() {
        ::nitro::onnx::text::SyncRunGuard guard{self->inFlight_};

        std::shared_ptr<const MorphEngine> engine;
        {
          std::unique_lock lock(self->mutex_);
          engine = self->engine_;
        }
        if (engine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
        }

        const auto split = ::nitro::onnx::text::splitWords(text);
        if (split.status == ::nitro::onnx::text::WordSplitStatus::InvalidUtf8) {
          throw TextException(TextErrorCode::InvalidUnicodeInput, "text is not well-formed UTF-8");
        }
        if (split.status == ::nitro::onnx::text::WordSplitStatus::OffsetOverflow) {
          throw TextException(TextErrorCode::InvalidInput, "the text is too long");
        }

        std::vector<MorphToken> tokens;
        tokens.reserve(split.tokens.size());
        for (const auto& token : split.tokens) {
          MorphToken out;
          out.text = token.text;
          out.start = static_cast<double>(token.start);
          out.end = static_cast<double>(token.end);
          // Zero analyses stay zero analyses: a token nobody can read is not the
          // same fact as a token with no inflection, and the caller decides.
          const auto analyses = engine->analyzeWord(token.text);
          out.analyses.reserve(analyses.size());
          for (const auto& analysis : analyses) out.analyses.push_back(convertAnalysis(analysis));
          tokens.push_back(std::move(out));
        }
        return tokens;
      });
}

std::shared_ptr<Promise<std::vector<std::string>>> NitroTextInflector::generate(
    const std::string& lemma, const UdFeatures& features) {
  if (::nitro::onnx::text::validateUtf8(lemma) != OffsetMapStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "lemma is not well-formed UTF-8");
  }

  const UdFeatureSet requested = toFeatureSet(features);
  const auto request = ::nitro::onnx::text::morph::requestForFeatures(requested);
  if (!request.has_value()) {
    throw TextException(TextErrorCode::FeatureUnavailable,
                        requested.empty()
                            ? "generate() needs a feature set that names an English slot"
                            : "the feature combination names no English slot");
  }

  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};
  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<std::string>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextInflector>(shared_from_this()), lemma,
             request = *request]() {
        ::nitro::onnx::text::SyncRunGuard guard{self->inFlight_};

        std::shared_ptr<const MorphEngine> engine;
        {
          std::unique_lock lock(self->mutex_);
          engine = self->engine_;
        }
        if (engine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
        }

        // The citation form is not a stored slot. Echo the spelling the caller
        // used rather than the table's: returning a normalised form here would
        // make `generate('go', {VerbForm: 'Inf'})` a silent lowercasing API.
        if (request.identity) {
          if (!::nitro::onnx::text::morph::isRegularAlphabet(
                  ::nitro::onnx::text::morph::asciiLower(lemma))) {
            throw TextException(TextErrorCode::ConfigInvalid,
                                "lemma must be ASCII letters with optional internal hyphens, got \"" +
                                    lemma + "\"");
          }
          return std::vector<std::string>{lemma};
        }
        return engine->generate(lemma, request.pos, request.slot);
      });
}

std::shared_ptr<Promise<std::vector<ParadigmEntry>>> NitroTextInflector::paradigm(
    const std::string& lemma) {
  if (::nitro::onnx::text::validateUtf8(lemma) != OffsetMapStatus::Ok) {
    throw TextException(TextErrorCode::InvalidUnicodeInput, "lemma is not well-formed UTF-8");
  }

  ::nitro::onnx::text::admitRun(mutex_, state_, inFlight_);
  ::nitro::onnx::text::SyncRunGuard sync{inFlight_};
  return ::nitro::onnx::text::spawnAdmitted<Promise<std::vector<ParadigmEntry>>>(
      sync, [self = std::dynamic_pointer_cast<NitroTextInflector>(shared_from_this()), lemma]() {
        ::nitro::onnx::text::SyncRunGuard guard{self->inFlight_};

        std::shared_ptr<const MorphEngine> engine;
        {
          std::unique_lock lock(self->mutex_);
          engine = self->engine_;
        }
        if (engine == nullptr) {
          throw TextException(TextErrorCode::NotLoaded, "load() has not completed");
        }

        std::vector<ParadigmEntry> entries;
        for (const auto& entry : engine->paradigm(lemma)) entries.push_back(convertParadigm(entry));
        return entries;
      });
}

std::shared_ptr<Promise<void>> NitroTextInflector::unload() {
  ::nitro::onnx::text::UnloadClaim claim(mutex_, state_, inFlight_);
  if (claim.empty()) return Promise<void>::resolved();

  auto task = Promise<void>::async(
      [self = std::dynamic_pointer_cast<NitroTextInflector>(shared_from_this())]() {
        {
          std::unique_lock lock(self->mutex_);
          self->engine_.reset();
          self->index_ = LexiconIndexInfo{};
          // The generated struct default-constructs the strings but leaves the bool
          // indeterminate; indexInfo() never reads it in this state, and leaving it
          // uninitialised would make that a load-bearing detail.
          self->index_.headwordList = false;
        }
        ::nitro::onnx::text::finishUnload(self->mutex_, self->state_);
      });
  claim.release();
  return task;
}

}  // namespace margelo::nitro::onnx::text