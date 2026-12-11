#include "morph/EnMorphRules.hpp"

#include <string>

namespace nitro::onnx::text::morph {
namespace {

bool isVowel(char ch) {
  switch (ch) {
    case 'a':
    case 'e':
    case 'i':
    case 'o':
    case 'u':
      return true;
    default:
      return false;
  }
}

bool isAsciiLetter(char ch) { return ch >= 'a' && ch <= 'z'; }

bool isConsonant(char ch) { return isAsciiLetter(ch) && !isVowel(ch); }

bool endsWith(std::string_view text, std::string_view suffix) {
  return text.size() >= suffix.size() && text.substr(text.size() - suffix.size()) == suffix;
}

/** Consonant + y: "try" -> "tries", "play" -> "plays". */
bool endsWithConsonantY(std::string_view lemma) {
  return lemma.size() >= 2 && lemma[lemma.size() - 1] == 'y' && !isVowel(lemma[lemma.size() - 2]);
}

std::string lemmaWithSuffix(std::string_view lemma, std::string_view suffix) {
  std::string out(lemma);
  out.append(suffix);
  return out;
}

/** Drops the trailing "y" and appends: "tries", "tried", "trier". */
std::string lemmaWithoutY(std::string_view lemma, std::string_view suffix) {
  std::string out(lemma.substr(0, lemma.size() - 1));
  out.append(suffix);
  return out;
}

/** Doubled final consonant plus the suffix: "run" -> "runned"-shape inputs. */
std::string lemmaWithDoubled(std::string_view lemma, std::string_view suffix) {
  std::string out(lemma);
  out.push_back(lemma.back());
  out.append(suffix);
  return out;
}

}  // namespace

bool isRegularAlphabet(std::string_view lemma) {
  if (lemma.empty()) return false;
  for (const char ch : lemma) {
    if (!isAsciiLetter(ch) && ch != '-') return false;
  }
  return lemma.front() != '-' && lemma.back() != '-';
}

bool doublesFinal(std::string_view lemma) {
  if (lemma.size() < 3) return false;
  const char c1 = lemma[lemma.size() - 3];
  const char vowel = lemma[lemma.size() - 2];
  const char c2 = lemma[lemma.size() - 1];
  if (!isConsonant(c1) || !isVowel(vowel) || !isConsonant(c2)) return false;
  // "w"/"x"/"y" never double; "l"/"s"/"f"/"z" are already long in the spelling
  // ("fall", "pass", "buzz"), so appending a third copy is always wrong.
  if (c2 == 'w' || c2 == 'x' || c2 == 'y' || c2 == 'l' || c2 == 's' || c2 == 'f' || c2 == 'z') return false;
  // One vowel letter in the whole word: "stop" doubles, "repeat" does not.
  int vowels = 0;
  for (const char ch : lemma) {
    if (isVowel(ch)) ++vowels;
  }
  return vowels == 1;
}

std::string pluralize(std::string_view lemma) {
  if (endsWith(lemma, "s") || endsWith(lemma, "x") || endsWith(lemma, "z") || endsWith(lemma, "ch") ||
      endsWith(lemma, "sh")) {
    return lemmaWithSuffix(lemma, "es");
  }
  if (endsWithConsonantY(lemma)) return lemmaWithoutY(lemma, "ies");
  return lemmaWithSuffix(lemma, "s");
}

std::string thirdPerson(std::string_view lemma) {
  if (endsWith(lemma, "s") || endsWith(lemma, "x") || endsWith(lemma, "z") || endsWith(lemma, "ch") ||
      endsWith(lemma, "sh") || endsWith(lemma, "o")) {
    return lemmaWithSuffix(lemma, "es");
  }
  if (endsWithConsonantY(lemma)) return lemmaWithoutY(lemma, "ies");
  return lemmaWithSuffix(lemma, "s");
}

std::string pastTense(std::string_view lemma) {
  if (endsWith(lemma, "e")) return lemmaWithSuffix(lemma, "d");
  if (endsWithConsonantY(lemma)) return lemmaWithoutY(lemma, "ied");
  if (doublesFinal(lemma)) return lemmaWithDoubled(lemma, "ed");
  return lemmaWithSuffix(lemma, "ed");
}

std::string presentParticiple(std::string_view lemma) {
  if (endsWith(lemma, "ie")) {
    std::string out(lemma.substr(0, lemma.size() - 2));
    out.append("ying");
    return out;
  }
  // "see" keeps the e ("seeing"), "make" drops it, but a stem ending in "ye"
  // keeps it so that "dye" is "dyeing" and not the unrelated "dying".
  if (endsWith(lemma, "ye")) return lemmaWithSuffix(lemma, "ing");
  if (endsWith(lemma, "e") && !endsWith(lemma, "ee")) {
    std::string out(lemma.substr(0, lemma.size() - 1));
    out.append("ing");
    return out;
  }
  if (doublesFinal(lemma)) return lemmaWithDoubled(lemma, "ing");
  return lemmaWithSuffix(lemma, "ing");
}

std::string comparative(std::string_view lemma) {
  if (endsWith(lemma, "e")) return lemmaWithSuffix(lemma, "r");
  if (endsWithConsonantY(lemma)) return lemmaWithoutY(lemma, "ier");
  if (doublesFinal(lemma)) return lemmaWithDoubled(lemma, "er");
  return lemmaWithSuffix(lemma, "er");
}

std::string superlative(std::string_view lemma) {
  if (endsWith(lemma, "e")) return lemmaWithSuffix(lemma, "st");
  if (endsWithConsonantY(lemma)) return lemmaWithoutY(lemma, "iest");
  if (doublesFinal(lemma)) return lemmaWithDoubled(lemma, "est");
  return lemmaWithSuffix(lemma, "est");
}

}  // namespace nitro::onnx::text::morph