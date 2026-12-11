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

bool usableLemma(std::string_view candidate) { return candidate.size() >= 2 && isRegularAlphabet(candidate); }

// Candidates are validated by regenerating the surface form: "wal" only survives
// if pastTense("wal") == "walked", which it does not. Without that check the
// stripper invents a lemma for every suffix length.
void addRuleAnalyses(const ParadigmTable& table, std::string_view word, std::vector<MorphAnalysis>& out) {
  const auto push = [&out, &table, word](const std::string& lemma, MorphPos pos, MorphSlot slot,
                                         const std::string& surface) {
    if (!usableLemma(lemma)) return;
    // A rule analysis of a form the table already knows would contradict it.
    if (!table.forms(lemma, pos, slot).empty()) return;
    // Reject the reading unless the rules would have produced this very word from
    // that lemma; and drop a candidate that only works because of a trailing "e"
    // when the shorter spelling produces the same surface form ("walke" vs
    // "walk" for "walked").
    const auto regenerate = [slot](const std::string& base) {
      switch (slot) {
        case MorphSlot::Plural:
          return pluralize(base);
        case MorphSlot::ThirdSg:
          return thirdPerson(base);
        case MorphSlot::Past:
        case MorphSlot::PastPart:
          return pastTense(base);
        case MorphSlot::PresPart:
          return presentParticiple(base);
        default:
          return std::string();
      }
    };
    if (regenerate(lemma) != surface) return;
    if (lemma.size() > 2 && lemma.back() == 'e' && regenerate(lemma.substr(0, lemma.size() - 1)) == surface) {
      return;
    }
    out.push_back(makeAnalysis(lemma, uposForPos(pos), featuresForSlot(slot), false));
  };

  const std::string surface(word);

  // Plural / third person singular. "ss" is excluded because "class" is not a
  // plural and stripping to "clas" would invent a lemma.
  if (endsWith(word, "s") && !endsWith(word, "ss") && word.size() > 2) {
    std::set<std::string> bases;
    bases.insert(std::string(word.substr(0, word.size() - 1)));
    if (endsWith(word, "es") && word.size() > 3) bases.insert(std::string(word.substr(0, word.size() - 2)));
    if (endsWith(word, "ies") && word.size() > 4) {
      std::string base(word.substr(0, word.size() - 3));
      base.push_back('y');
      bases.insert(base);
    }
    for (const std::string& base : bases) {
      push(base, MorphPos::Noun, MorphSlot::Plural, surface);
      push(base, MorphPos::Verb, MorphSlot::ThirdSg, surface);
    }
  }

  if (endsWith(word, "ed") && word.size() > 3) {
    std::set<std::string> bases;
    bases.insert(std::string(word.substr(0, word.size() - 2)));
    bases.insert(std::string(word.substr(0, word.size() - 1)));
    if (endsWith(word, "ied") && word.size() > 4) {
      std::string base(word.substr(0, word.size() - 3));
      base.push_back('y');
      bases.insert(base);
    }
    for (const std::string& base : bases) {
      push(base, MorphPos::Verb, MorphSlot::Past, surface);
      push(base, MorphPos::Verb, MorphSlot::PastPart, surface);
    }
  }

  if (endsWith(word, "ing") && word.size() > 4) {
    const std::string stem(word.substr(0, word.size() - 3));
    std::set<std::string> bases = {stem, stem + "e"};
    for (const std::string& base : bases) push(base, MorphPos::Verb, MorphSlot::PresPart, surface);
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

  // Rules only when the table said nothing: an irregular form is the table's job,
  // and a rule analysis next to it would be a second, weaker answer.
  if (analyses.empty()) addRuleAnalyses(table_, lower, analyses);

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

}  // namespace nitro::onnx::text::morph