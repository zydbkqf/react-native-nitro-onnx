#include "morph/MorphEngine.hpp"

#include "base/lemma_key.hpp"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "TextErrors.hpp"
#include "morph/EnMorphRules.hpp"

namespace nitro::onnx::text::morph {
namespace {

using Features = std::vector<std::pair<std::string, std::string>>;

MorphAnalysis makeAnalysis(std::string lemma, std::string_view upos, Features features, bool fromDictionary) {
  MorphAnalysis analysis;
  analysis.lemma = std::move(lemma);
  analysis.upos = std::string(upos);
  std::sort(features.begin(), features.end());
  analysis.features = std::move(features);
  analysis.fromDictionary = fromDictionary;
  return analysis;
}

bool endsWith(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

bool usableLemma(std::string_view candidate) {
  if (candidate.size() < 2 || !isRegularAlphabet(candidate)) return false;
  // No English stem is a lone consonant plus "y". The two-letter strawmen only
  // appear as the wrong reading of "dying"/"lying" ("dy", "ly"), where the stem
  // is "die"/"lie".
  return !(candidate.size() == 2 && candidate.back() == 'y');
}

bool isVowelLetter(char ch) {
  return ch == 'a' || ch == 'e' || ch == 'i' || ch == 'o' || ch == 'u';
}

bool isConsonantLetter(char ch) { return ch >= 'a' && ch <= 'z' && !isVowelLetter(ch); }

// Which stripping produced a base. The surface cannot say whether "using" is
// "use"+ing or "us"+ing, so the tie-break below reads the rule that made the
// candidate instead of re-running the forward table, which answers yes to both.
enum class Derivation {
  StripS,    // boxes   -> boxe
  StripEs,   // boxes   -> box
  IesToY,    // studies -> study
  StripEd,   // walked  -> walk
  StripD,    // walked  -> walke
  IedToY,    // carried -> carry
  StripIng,  // walking -> walk
  RestoreE,  // using   -> use
  YToIe,     // dying   -> die
  Undouble,  // cutting -> cut
};

struct Candidate {
  std::string lemma;
  MorphPos pos;
  MorphSlot slot;
  Derivation derivation;
};

std::string regenerateFor(MorphSlot slot, std::string_view base) {
  const std::string stem(base);
  switch (slot) {
    case MorphSlot::Plural:
      return pluralize(stem);
    case MorphSlot::ThirdSg:
      return thirdPerson(stem);
    case MorphSlot::Past:
    case MorphSlot::PastPart:
      return pastTense(stem);
    case MorphSlot::PresPart:
      return presentParticiple(stem);
    default:
      return std::string();
  }
}

// Regenerating the surface is necessary but not sufficient: several spellings
// regenerate it ("stop" and "stopp" both give "stopping"). This scores the two
// shapes English stems do not have, so the other candidate wins the tie.
int stemPenalty(std::string_view lemma) {
  int penalty = 0;
  if (lemma.back() == 'i') ++penalty;
  if (lemma.size() >= 2 && lemma[lemma.size() - 1] == lemma[lemma.size() - 2] &&
      isConsonantLetter(lemma.back())) {
    ++penalty;
  }
  return penalty;
}

// Which reading to keep when one spelling of the surface trims a trailing "e" from
// the other ("use"/"us" for "using"). Deciding it by "the trimmed one regenerates
// too" keeps the wrong one: "us", "los", "leav" all regenerate. English stems have
// no such endings, so the trimmed spelling loses whenever it ends like this.
// Chosen by counting every -ing/-ed surface in en_US where both spellings
// regenerate: this picks the right one in 7813 of 10421 cases, against 6185 for
// "always trim". It is the fallback, not the first word: with a lexicon loaded the
// spelling that is not a headword loses before this runs, and only pairs like
// "code"/"cod" and "bell"/"belle" - both real words - reach the shape test.
bool needsFinalE(std::string_view bare) {
  if (bare.size() < 3) return true;                          // "us", "di"
  const char last = bare.back();
  if (last == 'v' || last == 'u' || last == 'j' || last == 'q') return true;  // "leav", "argu"
  if (last == 'l' && isConsonantLetter(bare[bare.size() - 2])) return true;   // "gambl"
  // A single s/z/c/g after a vowel is the "e" we trimmed: "los", "rais", "choos",
  // "amaz", "danc", "charg". "focus"/"bias" are the exceptions we accept.
  return isVowelLetter(bare[bare.size() - 2]) &&
         (last == 's' || last == 'z' || last == 'c' || last == 'g');
}

enum class TrimmedPair { KeepTrimmed, KeepRestored, KeepBoth };

// Same question for a plural/third-person surface, where the "e" may belong to the
// suffix ("boxes", "goes") instead of the stem ("houses").
TrimmedPair resolveTrimmedPair(MorphSlot slot, std::string_view restored, std::string_view trimmed) {
  if (slot == MorphSlot::Plural || slot == MorphSlot::ThirdSg) {
    if (endsWith(trimmed, "o")) return TrimmedPair::KeepTrimmed;   // goes -> go
    // "axe" and "ax" are both words, and a three-letter stem is no evidence either
    // way; only from four letters on is "boxe"/"classe" a spelling, not a stem.
    if (restored.size() < 4) return TrimmedPair::KeepBoth;
    if (endsWith(trimmed, "x") || endsWith(trimmed, "z") || endsWith(trimmed, "ch") ||
        endsWith(trimmed, "sh") || endsWith(trimmed, "ss")) {
      return TrimmedPair::KeepTrimmed;                             // boxes, churches, classes
    }
    return TrimmedPair::KeepRestored;                              // houses, uses, roses
  }
  return needsFinalE(trimmed) ? TrimmedPair::KeepRestored : TrimmedPair::KeepTrimmed;
}

bool isRestoredForm(Derivation derivation) {
  // "die" for "dying" is the same shape as "walke" for "walked": a longer
  // spelling that competes with the trimmed one. Its trimmed twin is "dy", which
  // usableLemma already rejects, so the pair never forms - listed here so the
  // recorded derivation is read, not just written.
  return derivation == Derivation::RestoreE || derivation == Derivation::StripD ||
         derivation == Derivation::StripS || derivation == Derivation::YToIe;
}

bool isTrimmedCounterpart(Derivation derivation) {
  return derivation == Derivation::StripIng || derivation == Derivation::StripEd ||
         derivation == Derivation::StripEs || derivation == Derivation::Undouble;
}

// English stems never end in a doubled consonant outside -ll, -ss, -ff, -zz
// ("fall", "miss", "buzz"), so a stripped stem like "stopp" or "cutt" gets its
// un-doubled spelling as a competing candidate. The real stems above are left
// alone, which is why "falling" does not become "fal".
bool doublesAfterStripping(std::string_view stem) {
  if (stem.size() < 3) return false;
  if (stem[stem.size() - 1] != stem[stem.size() - 2]) return false;
  const char doubled = stem.back();
  return doubled != 'l' && doubled != 's' && doubled != 'f' && doubled != 'z';
}

struct Base {
  std::string lemma;
  Derivation derivation;
};

void addBase(std::vector<Base>& bases, std::string lemma, Derivation derivation) {
  const bool known = std::any_of(bases.begin(), bases.end(),
                                 [&lemma](const Base& base) { return base.lemma == lemma; });
  if (!known) bases.push_back({std::move(lemma), derivation});
}

void addStrippedStem(std::vector<Base>& bases, std::string stem, Derivation stripped) {
  if (doublesAfterStripping(stem)) addBase(bases, stem.substr(0, stem.size() - 1), Derivation::Undouble);
  addBase(bases, std::move(stem), stripped);
}

// Candidates are validated by regenerating the surface form: "wal" only survives
// if pastTense("wal") == "walked", which it does not. Without that check the
// stripper invents a lemma for every suffix length.
void addRuleAnalyses(const ParadigmTable& table, const WordLexicon* lexicon, std::string_view word,
                     std::vector<MorphAnalysis>& out) {
  const std::string surface(word);
  std::vector<Candidate> candidates;

  // Plural / third person singular. "ss" is excluded because "class" is not a
  // plural and stripping to "clas" would invent a lemma.
  if (endsWith(word, "s") && !endsWith(word, "ss") && word.size() > 2) {
    std::vector<Base> bases;
    addStrippedStem(bases, std::string(word.substr(0, word.size() - 1)), Derivation::StripS);
    if (endsWith(word, "es") && word.size() > 3) {
      addStrippedStem(bases, std::string(word.substr(0, word.size() - 2)), Derivation::StripEs);
    }
    if (endsWith(word, "ies") && word.size() > 4) {
      std::string base(word.substr(0, word.size() - 3));
      base.push_back('y');
      addBase(bases, std::move(base), Derivation::IesToY);
    }
    for (const Base& base : bases) {
      candidates.push_back({base.lemma, MorphPos::Noun, MorphSlot::Plural, base.derivation});
      candidates.push_back({base.lemma, MorphPos::Verb, MorphSlot::ThirdSg, base.derivation});
    }
  }

  if (endsWith(word, "ed") && word.size() > 3) {
    std::vector<Base> bases;
    addStrippedStem(bases, std::string(word.substr(0, word.size() - 2)), Derivation::StripEd);
    addBase(bases, std::string(word.substr(0, word.size() - 1)), Derivation::StripD);
    if (endsWith(word, "ied") && word.size() > 4) {
      std::string base(word.substr(0, word.size() - 3));
      base.push_back('y');
      addBase(bases, std::move(base), Derivation::IedToY);
    }
    for (const Base& base : bases) {
      candidates.push_back({base.lemma, MorphPos::Verb, MorphSlot::Past, base.derivation});
      candidates.push_back({base.lemma, MorphPos::Verb, MorphSlot::PastPart, base.derivation});
    }
  }

  if (endsWith(word, "ing") && word.size() > 4) {
    const std::string stem(word.substr(0, word.size() - 3));
    std::vector<Base> bases;
    addStrippedStem(bases, stem, Derivation::StripIng);
    // "make" needs the e back, "fall" does not: a stem that already ends in a
    // doubled consonant got that length from the spelling, not from a dropped
    // "e", and "falle" would then beat the real "fall" on penalty.
    const bool doubledEnd =
        stem.size() >= 2 && stem.back() == stem[stem.size() - 2] && isConsonantLetter(stem.back());
    if (!doubledEnd) addBase(bases, stem + "e", Derivation::RestoreE);
    // "dying"/"lying": the stem is "die"/"lie", and the "y" here replaced "ie".
    if (stem.size() == 2 && stem.back() == 'y') {
      addBase(bases, std::string(1, stem.front()) + "ie", Derivation::YToIe);
    }
    for (const Base& base : bases) {
      candidates.push_back({base.lemma, MorphPos::Verb, MorphSlot::PresPart, base.derivation});
    }
  }

  // Everything below works on survived candidates only, so "walke" cannot answer
  // for a slot on the strength of "walk" being filtered out later for another
  // reason.
  std::vector<Candidate> survived;
  for (const Candidate& candidate : candidates) {
    if (!usableLemma(candidate.lemma)) continue;
    // A rule analysis of a slot the table already fills would contradict it.
    if (!table.forms(candidate.lemma, candidate.pos, candidate.slot).empty()) continue;
    if (regenerateFor(candidate.slot, candidate.lemma) != surface) continue;
    survived.push_back(candidate);
  }

  // One surface, two spellings: keep the one the rules would have started from.
  std::vector<bool> dropped(survived.size(), false);
  const auto findSame = [&survived](const Candidate& self, std::string_view lemma, bool trimmedOnly) -> long {
    for (size_t index = 0; index < survived.size(); ++index) {
      const Candidate& other = survived[index];
      if (other.lemma != lemma || other.pos != self.pos || other.slot != self.slot) continue;
      if (trimmedOnly != isTrimmedCounterpart(other.derivation)) continue;
      return static_cast<long>(index);
    }
    return -1;
  };
  for (size_t index = 0; index < survived.size(); ++index) {
    const Candidate& restored = survived[index];
    if (!isRestoredForm(restored.derivation)) continue;
    // "tried"/"tries": the "ie" spelling ("trie") competes with the y stem
    // ("try"). Two letters of "ie" are not enough evidence ("die" for "died").
    if (endsWith(restored.lemma, "ie") && restored.lemma.size() >= 4) {
      std::string y(restored.lemma.substr(0, restored.lemma.size() - 2));
      y.push_back('y');
      const long twin = findSame(restored, y, false);
      if (twin >= 0 && (survived[twin].derivation == Derivation::IesToY ||
                        survived[twin].derivation == Derivation::IedToY)) {
        dropped[index] = true;
        continue;
      }
    }
    if (restored.lemma.size() < 3 || restored.lemma.back() != 'e') continue;
    const std::string trimmed = restored.lemma.substr(0, restored.lemma.size() - 1);
    const long twin = findSame(restored, trimmed, true);
    if (twin < 0) continue;
    switch (resolveTrimmedPair(restored.slot, restored.lemma, trimmed)) {
      case TrimmedPair::KeepRestored:
        // The shape test restores too eagerly ("focus" ends like a dropped "e").
        // The list may overturn a decision, but only with positive evidence about
        // both spellings: "focus" is a word and "focuse" is not.
        if (lexicon != nullptr && lexicon->contains(trimmed) && !lexicon->contains(restored.lemma)) {
          dropped[index] = true;
        } else {
          dropped[twin] = true;
        }
        break;
      case TrimmedPair::KeepTrimmed:
        // The mirror case: "abat" regenerates "abating" but is not a word.
        if (lexicon != nullptr && lexicon->contains(restored.lemma) && !lexicon->contains(trimmed)) {
          dropped[twin] = true;
        } else {
          dropped[index] = true;
        }
        break;
      case TrimmedPair::KeepBoth:
        // Never overturned. "ax"/"axe" are both words and en_US lists only "ax";
        // a single American list cannot be the authority that removes a spelling
        // the rules deliberately kept.
        break;
    }
  }

  for (size_t index = 0; index < survived.size(); ++index) {
    if (dropped[index]) continue;
    const Candidate& candidate = survived[index];
    // Drop a candidate whose spelling another candidate for the same slot beats
    // ("stopp" behind "stop", "carri" behind "carry").
    const int penalty = stemPenalty(candidate.lemma);
    if (penalty > 0) {
      const bool beaten = std::any_of(survived.begin(), survived.end(), [&](const Candidate& other) {
        const size_t other_index = static_cast<size_t>(&other - survived.data());
        return !dropped[other_index] && other.pos == candidate.pos && other.slot == candidate.slot &&
               stemPenalty(other.lemma) < penalty &&
               regenerateFor(other.slot, other.lemma) == surface;
      });
      if (beaten) continue;
    }
    out.push_back(makeAnalysis(candidate.lemma, uposForPos(candidate.pos), featuresForSlot(candidate.slot), false));
  }
}

bool lessAnalysis(const MorphAnalysis& left, const MorphAnalysis& right) {
  if (left.fromDictionary != right.fromDictionary) return left.fromDictionary;
  if (left.upos != right.upos) return left.upos < right.upos;
  if (left.lemma != right.lemma) return left.lemma < right.lemma;
  // Two analyses of the same lemma/pos differ only in features ("bank, Case=Nom"
  // vs "bank, Case=Acc"); without this key the order would follow container
  // traversal order and differ between libc++ and libstdc++.
  return canonicalFeatureTuple(left) < canonicalFeatureTuple(right);
}

}  // namespace

std::string canonicalFeatureTuple(const MorphAnalysis& analysis) {
  std::string out;
  for (const auto& [name, value] : analysis.features) {
    if (!out.empty()) out.push_back(';');
    out.append(name);
    out.push_back('=');
    out.append(value);
  }
  return out;
}

std::string_view uposForPos(MorphPos pos) {
  switch (pos) {
    case MorphPos::Noun:
      return "NOUN";
    case MorphPos::Verb:
      return "VERB";
    case MorphPos::Adjective:
      return "ADJ";
  }
  return "X";
}

std::string asciiLower(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (const char ch : text) {
    out.push_back(ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch);
  }
  return out;
}

InflectorIndexIdentity describeInflectorIndex(std::string_view tableDigest,
                                             std::string_view lexiconDigest) {
  InflectorIndexIdentity identity;
  identity.normalizationOrder = "nfc-then-lower";
  identity.unicodeVersion = std::string(::nitro::onnx::text::kLemmaUnicodeVersion);
  identity.lowercaseMappingDigest = ::nitro::onnx::text::kLowercaseMappingDigest;
  identity.dictionaryDigest = ::nitro::onnx::text::combineIndexDigests(tableDigest, lexiconDigest);
  identity.indexRevision = ::nitro::onnx::text::deriveIndexRevision(
      identity.normalizationOrder, identity.unicodeVersion, identity.lowercaseMappingDigest,
      identity.dictionaryDigest);
  // Derived here rather than by the caller: "the list was part of this identity"
  // and "the list contributed to the digest" are one fact, not two.
  identity.headwordList = !lexiconDigest.empty();
  return identity;
}

std::vector<std::pair<std::string, std::string>> featuresForSlot(MorphSlot slot) {
  switch (slot) {
    case MorphSlot::Plural:
      return {{"Number", "Plur"}};
    case MorphSlot::Past:
      return {{"Tense", "Past"}, {"VerbForm", "Fin"}};
    case MorphSlot::PastPart:
      return {{"Tense", "Past"}, {"VerbForm", "Part"}};
    case MorphSlot::PresPart:
      return {{"VerbForm", "Ger"}};
    case MorphSlot::ThirdSg:
      return {{"Number", "Sing"}, {"Person", "3"}, {"Tense", "Pres"}, {"VerbForm", "Fin"}};
    case MorphSlot::Cmp:
      return {{"Degree", "Cmp"}};
    case MorphSlot::Sup:
      return {{"Degree", "Sup"}};
  }
  return {};
}

std::vector<MorphAnalysis> MorphEngine::analyzeWord(std::string_view word) const {
  std::vector<MorphAnalysis> analyses;
  const std::string lower = asciiLower(word);
  if (!isRegularAlphabet(lower)) return analyses;

  // Base form we know from the table ("go", "mouse", "good").
  const std::vector<MorphPos> positions = {MorphPos::Noun, MorphPos::Verb, MorphPos::Adjective};
  if (table_.hasLemma(lower)) {
    for (const MorphPos pos : positions) {
      // A pos counts as present when any of its slots has stored forms; the
      // table has no other way to say "this lemma is a verb".
      bool known = false;
      for (int index = 0; index <= static_cast<int>(MorphSlot::Sup) && !known; ++index) {
        const auto slot = static_cast<MorphSlot>(index);
        if (posHasSlot(pos, slot) && !table_.forms(lower, pos, slot).empty()) known = true;
      }
      if (!known) continue;
      Features features;
      if (pos == MorphPos::Noun) features = {{"Number", "Sing"}};
      if (pos == MorphPos::Verb) features = {{"VerbForm", "Inf"}};
      analyses.push_back(makeAnalysis(lower, uposForPos(pos), std::move(features), true));
    }
  }

  // Inflected forms the table stores, one analysis per stored slot.
  for (const auto& [lemma, pos] : table_.lemmasOf(lower)) {
    for (int index = 0; index <= static_cast<int>(MorphSlot::Sup); ++index) {
      const auto slot = static_cast<MorphSlot>(index);
      if (!posHasSlot(pos, slot)) continue;
      const auto forms = table_.forms(lemma, pos, slot);
      const bool stored = std::any_of(forms.begin(), forms.end(),
                                     [&lower](std::string_view form) { return form == lower; });
      if (stored) {
        analyses.push_back(makeAnalysis(lemma, uposForPos(pos), featuresForSlot(slot), true));
      }
    }
  }

  // Rules run even when the table matched: the table covers one lemma/slot, and
  // suppressing the rules for the whole surface loses readings the table has no
  // opinion on ("axes" is axis plural, axe plural and ax plural). A rule reading
  // of a slot the table fills is filtered inside addRuleAnalyses, and the dedupe
  // below keeps the dictionary copy when both describe the same analysis.
  addRuleAnalyses(table_, lexicon_.get(), lower, analyses);

  std::sort(analyses.begin(), analyses.end(), lessAnalysis);
  // Identical analyses can arrive twice ("sheep" is both the lemma and its own
  // plural); the caller should not have to dedupe.
  analyses.erase(std::unique(analyses.begin(), analyses.end(),
                             [](const MorphAnalysis& a, const MorphAnalysis& b) {
                               return a.lemma == b.lemma && a.upos == b.upos &&
                                      canonicalFeatureTuple(a) == canonicalFeatureTuple(b);
                             }),
                 analyses.end());
  return analyses;
}

std::vector<std::string> MorphEngine::generate(std::string_view lemma, MorphPos pos, MorphSlot slot) const {
  const std::string lower = asciiLower(lemma);
  if (!isRegularAlphabet(lower)) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "lemma must be ASCII letters with optional internal hyphens, got \"" +
                            std::string(lemma) + "\"");
  }

  const auto stored = table_.forms(lower, pos, slot);
  if (!stored.empty()) {
    std::vector<std::string> out;
    out.reserve(stored.size());
    for (const std::string_view form : stored) out.emplace_back(form);
    return out;
  }

  // No stored forms means the rules apply. This includes a lemma the table knows
  // but only for other slots: go/PresPart is "going", not an exception.
  //
  // Comparison is the one exception, and it is the same exception paradigm() makes:
  // whether "beautiful" takes -er turns on syllable count and stress, which the
  // spelling does not carry, so a lemma the table does not compare must not get an
  // invented "beautifuler" from this entry point either.
  if (pos == MorphPos::Adjective && (slot == MorphSlot::Cmp || slot == MorphSlot::Sup)) {
    throw TextException(TextErrorCode::FeatureUnavailable,
                        "adjective " + std::string(slot == MorphSlot::Cmp ? "comparative" : "superlative") +
                            " needs syllable and stress data the spelling does not carry, and the shipped "
                            "table has no entry for \"" +
                            lower + "\"");
  }

  switch (slot) {
    case MorphSlot::Plural:
      return {pluralize(lower)};
    case MorphSlot::Past:
    case MorphSlot::PastPart:
      return {pastTense(lower)};
    case MorphSlot::PresPart:
      return {presentParticiple(lower)};
    case MorphSlot::ThirdSg:
      return {thirdPerson(lower)};
    case MorphSlot::Cmp:
      return {comparative(lower)};
    case MorphSlot::Sup:
      return {superlative(lower)};
  }
  return {};
}

std::vector<ParadigmEntry> MorphEngine::paradigm(std::string_view lemma) const {
  const std::string lower = asciiLower(lemma);
  if (!isRegularAlphabet(lower)) {
    throw TextException(TextErrorCode::ConfigInvalid,
                        "lemma must be ASCII letters with optional internal hyphens, got \"" +
                            std::string(lemma) + "\"");
  }

  // A form the table already assigns to another lemma is not a lemma of ours.
  // "better" is the comparative of good, and calling it an adjective lemma would
  // make up a word the data does not claim.
  if (!table_.hasLemma(lower) && !table_.lemmasOf(lower).empty()) return {};

  const auto baseFeatures = [](MorphPos pos) -> Features {
    switch (pos) {
      case MorphPos::Noun:
        return {{"Number", "Sing"}};
      case MorphPos::Verb:
        return {{"VerbForm", "Inf"}};
      case MorphPos::Adjective:
        return {};
    }
    return {};
  };

  std::vector<ParadigmEntry> entries;
  for (const MorphPos pos : {MorphPos::Noun, MorphPos::Verb, MorphPos::Adjective}) {
    std::vector<ParadigmForm> forms;
    bool basis = false;
    for (int index = 0; index <= static_cast<int>(MorphSlot::Sup); ++index) {
      const auto slot = static_cast<MorphSlot>(index);
      if (posHasSlot(pos, slot) && !table_.forms(lower, pos, slot).empty()) basis = true;
    }
    // Adjective comparison is not productive (it turns on syllable count and
    // stress), so "walk" must not answer with "walker"/"walkest".
    if (!basis && pos == MorphPos::Adjective) continue;

    ParadigmForm base;
    base.form = lower;
    base.features = baseFeatures(pos);
    base.fromDictionary = basis;
    forms.push_back(std::move(base));

    for (int index = 0; index <= static_cast<int>(MorphSlot::Sup); ++index) {
      const auto slot = static_cast<MorphSlot>(index);
      if (!posHasSlot(pos, slot)) continue;
      const auto stored = table_.forms(lower, pos, slot);
      if (!stored.empty()) {
        for (const std::string_view form : stored) {
          forms.push_back({std::string(form), featuresForSlot(slot), true});
        }
        continue;
      }
      // No stored forms means the rules apply, which is exactly what generate()
      // answers for the same slot: the two entry points must not disagree.
      std::string generated;
      switch (slot) {
        case MorphSlot::Plural:
          generated = pluralize(lower);
          break;
        case MorphSlot::Past:
        case MorphSlot::PastPart:
          generated = pastTense(lower);
          break;
        case MorphSlot::PresPart:
          generated = presentParticiple(lower);
          break;
        case MorphSlot::ThirdSg:
          generated = thirdPerson(lower);
          break;
        case MorphSlot::Cmp:
          generated = comparative(lower);
          break;
        case MorphSlot::Sup:
          generated = superlative(lower);
          break;
      }
      forms.push_back({std::move(generated), featuresForSlot(slot), false});
    }
    entries.push_back({std::string(uposForPos(pos)), basis, std::move(forms)});
  }
  return entries;
}

}  // namespace nitro::onnx::text::morph