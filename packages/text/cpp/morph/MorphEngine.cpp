#include "morph/MorphEngine.hpp"

#include <algorithm>
#include <set>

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

struct Candidate {
  std::string lemma;
  MorphPos pos;
  MorphSlot slot;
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

// Variants that only exist because the surface is ambiguous, where the other
// spelling is the one the forward rules start from: "walke" for "walked",
// "studie" for "studies". The "ie" rule needs two letters in front of it so that
// "die" survives for "died" (its y-spelling "dy" is not a stem). The trailing "e"
// rule only fires when the shorter spelling is not itself a doubtful stem,
// otherwise "die" would be dropped in favour of "di".
bool losesToSpelling(std::string_view lemma, const std::string& surface, MorphSlot slot) {
  const auto plausible = [](std::string_view shorter) {
    if (!usableLemma(shorter)) return false;
    // A doubled consonant is not disqualifying here: "hoppe" loses to "hopp",
    // whose un-doubled "hop" is the stem. Only the final-"i" shape ("di") is
    // enough to keep the longer spelling ("die").
    const bool doubled = shorter.size() >= 2 && shorter.back() == shorter[shorter.size() - 2];
    return stemPenalty(shorter) == 0 || doubled;
  };
  if (endsWith(lemma, "ie") && lemma.size() >= 4) {
    std::string y(lemma.substr(0, lemma.size() - 2));
    y.push_back('y');
    if (plausible(y) && regenerateFor(slot, y) == surface) return true;
  }
  if (lemma.size() <= 2 || lemma.back() != 'e') return false;
  const std::string_view shorter = lemma.substr(0, lemma.size() - 1);
  if (!plausible(shorter) || regenerateFor(slot, shorter) != surface) return false;
  // Past and participle: the "e" is often ours ("walke" for "walked", "cutte" for
  // "cutting"), so the shorter spelling is the stem the rules start from.
  if (slot == MorphSlot::Past || slot == MorphSlot::PastPart || slot == MorphSlot::PresPart) return true;
  // Plural and third person: after x, ch, sh and o the "e" is the suffix's
  // ("boxes", "churches", "goes"). "axe" is the exception that survives on length:
  // three-letter stems ending in "xe" are words, four-letter ones ("boxe") are not.
  if (endsWith(shorter, "o")) return true;
  if (lemma.size() < 4) return false;
  return endsWith(shorter, "x") || endsWith(shorter, "ch") || endsWith(shorter, "sh");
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

void addStrippedStem(std::set<std::string>& bases, std::string stem) {
  if (doublesAfterStripping(stem)) bases.insert(stem.substr(0, stem.size() - 1));
  bases.insert(std::move(stem));
}

// Candidates are validated by regenerating the surface form: "wal" only survives
// if pastTense("wal") == "walked", which it does not. Without that check the
// stripper invents a lemma for every suffix length.
void addRuleAnalyses(const ParadigmTable& table, std::string_view word, std::vector<MorphAnalysis>& out) {
  const std::string surface(word);
  std::vector<Candidate> candidates;

  // Plural / third person singular. "ss" is excluded because "class" is not a
  // plural and stripping to "clas" would invent a lemma.
  if (endsWith(word, "s") && !endsWith(word, "ss") && word.size() > 2) {
    std::set<std::string> bases;
    addStrippedStem(bases, std::string(word.substr(0, word.size() - 1)));
    if (endsWith(word, "es") && word.size() > 3) addStrippedStem(bases, std::string(word.substr(0, word.size() - 2)));
    if (endsWith(word, "ies") && word.size() > 4) {
      std::string base(word.substr(0, word.size() - 3));
      base.push_back('y');
      bases.insert(base);
    }
    for (const std::string& base : bases) {
      candidates.push_back({base, MorphPos::Noun, MorphSlot::Plural});
      candidates.push_back({base, MorphPos::Verb, MorphSlot::ThirdSg});
    }
  }

  if (endsWith(word, "ed") && word.size() > 3) {
    std::set<std::string> bases;
    addStrippedStem(bases, std::string(word.substr(0, word.size() - 2)));
    bases.insert(std::string(word.substr(0, word.size() - 1)));
    if (endsWith(word, "ied") && word.size() > 4) {
      std::string base(word.substr(0, word.size() - 3));
      base.push_back('y');
      bases.insert(base);
    }
    for (const std::string& base : bases) {
      candidates.push_back({base, MorphPos::Verb, MorphSlot::Past});
      candidates.push_back({base, MorphPos::Verb, MorphSlot::PastPart});
    }
  }

  if (endsWith(word, "ing") && word.size() > 4) {
    const std::string stem(word.substr(0, word.size() - 3));
    std::set<std::string> bases;
    addStrippedStem(bases, stem);
    // "make" needs the e back, "fall" does not: a stem that already ends in a
    // doubled consonant got that length from the spelling, not from a dropped
    // "e", and "falle" would then beat the real "fall" on penalty.
    const bool doubledEnd =
        stem.size() >= 2 && stem.back() == stem[stem.size() - 2] && isConsonantLetter(stem.back());
    if (!doubledEnd) bases.insert(stem + "e");
    // "dying"/"lying": the stem is "die"/"lie", and the "y" here replaced "ie".
    if (stem.size() == 2 && stem.back() == 'y') {
      bases.insert(std::string(1, stem.front()) + "ie");
    }
    for (const std::string& base : bases) candidates.push_back({base, MorphPos::Verb, MorphSlot::PresPart});
  }

  for (const Candidate& candidate : candidates) {
    if (!usableLemma(candidate.lemma)) continue;
    // A rule analysis of a slot the table already fills would contradict it.
    if (!table.forms(candidate.lemma, candidate.pos, candidate.slot).empty()) continue;
    if (regenerateFor(candidate.slot, candidate.lemma) != surface) continue;
    if (losesToSpelling(candidate.lemma, surface, candidate.slot)) continue;
    // Drop a candidate whose spelling another candidate for the same slot beats
    // ("stopp" behind "stop", "carri" behind "carry").
    const int penalty = stemPenalty(candidate.lemma);
    if (penalty > 0) {
      const bool beaten = std::any_of(candidates.begin(), candidates.end(), [&](const Candidate& other) {
        return other.pos == candidate.pos && other.slot == candidate.slot && usableLemma(other.lemma) &&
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
  addRuleAnalyses(table_, lower, analyses);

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