#include "LemmaEngine.hpp"

#include <algorithm>
#include <cctype>

#include "base/lemma_key.hpp"
#include "base/sha256.hpp"
#include "base/utf8_offset.hpp"
#include "base/word_splitter.hpp"

namespace nitro::onnx::text {

namespace {

// Lower-case only the ASCII letters; lemma resources are English.
std::string asciiLower(const std::string& word) {
  std::string out = word;
  for (char& character : out) {
    if (character >= 'A' && character <= 'Z') {
      character = static_cast<char>(character - 'A' + 'a');
    }
  }
  return out;
}

bool allAsciiLetters(const std::string& word) {
  if (word.empty()) return false;
  for (char character : word) {
    if (!((character >= 'a' && character <= 'z') || (character >= 'A' && character <= 'Z'))) {
      return false;
    }
  }
  return true;
}

// A doubled consonant before the suffix was produced by the inflection
// (`stopped -> stop`, `running -> run`); undo it only at the tail.
bool dropDoubledTail(std::string& stem) {
  const size_t length = stem.size();
  if (length < 3) return false;
  const char last = static_cast<char>(std::tolower(stem[length - 1]));
  const char previous = static_cast<char>(std::tolower(stem[length - 2]));
  if (last != previous) return false;
  if (!(last == 'b' || last == 'd' || last == 'g' || last == 'l' || last == 'm' || last == 'n' ||
        last == 'p' || last == 'r' || last == 't')) {
    return false;
  }
  stem.pop_back();
  return true;
}

bool endsWith(const std::string& word, const char* suffix) {
  const size_t suffixLength = std::string_view(suffix).size();
  return word.size() >= suffixLength &&
         word.compare(word.size() - suffixLength, suffixLength, suffix) == 0;
}

bool isVowel(char character) {
  character = static_cast<char>(std::tolower(character));
  return character == 'a' || character == 'e' || character == 'i' || character == 'o' ||
         character == 'u';
}

// The stem keeps at least two letters and one vowel; `-s` on `bus`/`this` and
// `-ss` words must not fire.
bool usableStem(const std::string& stem) {
  if (stem.size() < 2) return false;
  return std::any_of(stem.begin(), stem.end(), isVowel);
}

}  // namespace

LemmaDictionaryStatus LemmaDictionary::load(std::string_view bytes) {
  if (validateUtf8(bytes) != OffsetMapStatus::Ok) return LemmaDictionaryStatus::InvalidUtf8;

  // Parse into a local map: every failure below returns with `this` untouched.
  std::unordered_map<std::string, std::string> parsed;

  size_t lineStart = 0;
  while (lineStart <= bytes.size()) {
    size_t lineEnd = bytes.find('\n', lineStart);
    if (lineEnd == std::string_view::npos) lineEnd = bytes.size();
    std::string_view line = bytes.substr(lineStart, lineEnd - lineStart);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    lineStart = lineEnd + 1;

    if (line.empty()) continue;
    if (line.front() == '#') continue;

    const size_t tab = line.find('\t');
    if (tab == std::string_view::npos) return LemmaDictionaryStatus::InvalidLine;
    std::string_view word = line.substr(0, tab);
    std::string_view lemma = line.substr(tab + 1);
    if (word.empty() || lemma.empty() || lemma.find('\t') != std::string_view::npos) {
      return LemmaDictionaryStatus::InvalidLine;
    }
    // Keys are normalized on the way in and on the way out (P2-gaps §9.4), so
    // `Straße` and `STRAẞE` are one entry, and two spellings that collapse to
    // the same key are a duplicate rather than a silent last-one-wins.
    std::string key;
    if (normalizeLemmaKey(word, key) != LemmaKeyStatus::Ok) return LemmaDictionaryStatus::InvalidUtf8;
    if (!parsed.emplace(std::move(key), std::string(lemma)).second) {
      return LemmaDictionaryStatus::DuplicateEntry;
    }
  }
  // Commit only now: the digest and the entries are published together, so no
  // reader can observe one without the other.
  entries_ = std::move(parsed);
  // Digest the bytes, not the entries: reordering lines produces an identical
  // lookup table but a different artifact, and a revision that called those the
  // same would hide the difference from whoever compares two devices.
  digest_ = sha256Hex(bytes);
  loaded_ = true;
  return LemmaDictionaryStatus::Ok;
}

const std::string* LemmaDictionary::lookup(std::string_view word) const {
  std::string key;
  return lookup(word, key);
}

const std::string* LemmaDictionary::lookup(std::string_view word, std::string& keyScratch) const {
  if (normalizeLemmaKey(word, keyScratch) != LemmaKeyStatus::Ok) return nullptr;
  const auto found = entries_.find(keyScratch);
  return found == entries_.end() ? nullptr : &found->second;
}

std::optional<LemmaIndexInfo> describeLemmaIndex(const LemmaDictionary& dictionary) {
  if (!dictionary.loaded()) return std::nullopt;
  LemmaIndexInfo info;
  info.unicodeVersion = std::string(kLemmaUnicodeVersion);
  info.lowercaseMappingDigest = kLowercaseMappingDigest;
  info.dictionaryDigest = dictionary.digest();
  const std::string joined = info.normalizationOrder + "\n" + info.unicodeVersion + "\n" +
                             info.lowercaseMappingDigest + "\n" + info.dictionaryDigest;
  // 16 characters is enough to tell two builds apart and short enough to print
  // in a log line next to the lemmas it explains.
  info.indexRevision = sha256Hex(joined).substr(0, 16);
  return info;
}

std::string restoreByRule(const std::string& word, const LemmaDictionary& dictionary) {
  if (!allAsciiLetters(word)) return {};
  const std::string lower = asciiLower(word);
  if (lower.size() < 3) return {};

  // Up to four lookups per word, all sharing one key buffer. The stems built here
  // still allocate (`stem + "e"`); that is the next thing to look at, not this.
  std::string key;

  // -ies -> y (`studies` -> `study`), never after a vowel (`ties` is a dict word).
  if (endsWith(lower, "ies") && lower.size() > 3) {
    const std::string stem = lower.substr(0, lower.size() - 3);
    if (usableStem(stem) && !isVowel(stem.back())) return stem + "y";
  }

  // -es: only after sibilants, otherwise the word is a plain -s plural.
  if (endsWith(lower, "es") && lower.size() > 3) {
    const std::string stem = lower.substr(0, lower.size() - 2);
    if (usableStem(stem)) {
      const std::string tail = lower.substr(lower.size() - 4, 2);
      const char before = lower[lower.size() - 3];
      if (tail == "ch" || tail == "sh" || before == 's' || before == 'x' || before == 'z') {
        return stem;
      }
      if (endsWith(lower, "oes")) return stem;  // `goes` -> `go`
    }
  }

  if (endsWith(lower, "s") && lower.size() > 3 && !endsWith(lower, "ss") &&
      !endsWith(lower, "us") && !endsWith(lower, "is")) {
    const std::string stem = lower.substr(0, lower.size() - 1);
    if (usableStem(stem)) return stem;
  }

  // -ied -> y (`studied` -> `study`); checked on the full word because stripping
  // `-ed` first would leave `studi`.
  if (endsWith(lower, "ied") && lower.size() > 3) {
    const std::string stem = lower.substr(0, lower.size() - 3);
    if (usableStem(stem) && !isVowel(stem.back())) return stem + "y";
  }

  if (endsWith(lower, "ed") && lower.size() > 3) {
    std::string stem = lower.substr(0, lower.size() - 2);
    dropDoubledTail(stem);
    if (dictionary.lookup(stem + "e", key) != nullptr) return stem + "e";
    if (usableStem(stem)) return stem;
  }

  if (endsWith(lower, "ing") && lower.size() > 4) {
    std::string stem = lower.substr(0, lower.size() - 3);
    if (endsWith(stem, "y") && stem.size() > 2) return stem;  // `studying` handled by dict
    dropDoubledTail(stem);
    if (dictionary.lookup(stem + "e", key) != nullptr) return stem + "e";
    if (usableStem(stem)) return stem;
  }

  // Comparative / superlative: only a dictionary-confirmed base counts, so
  // `bigger -> big` works while `runner -> runn` never reaches the caller.
  const auto confirmedStem = [&](const std::string& raw) -> std::string {
    std::string stem = raw;
    dropDoubledTail(stem);
    if (dictionary.lookup(stem, key) != nullptr) return stem;
    if (dictionary.lookup(stem + "e", key) != nullptr) return stem + "e";
    return std::string();
  };

  if (endsWith(lower, "est") && lower.size() > 4) {
    const std::string stem = confirmedStem(lower.substr(0, lower.size() - 3));
    if (!stem.empty()) return stem;
  }

  if (endsWith(lower, "er") && lower.size() > 4) {
    const std::string stem = confirmedStem(lower.substr(0, lower.size() - 2));
    if (!stem.empty()) return stem;
  }

  return {};
}

LemmaResult lemmatize(const LemmaDictionary& dictionary, std::string_view utf8) {
  LemmaResult result;
  if (validateUtf8(utf8) != OffsetMapStatus::Ok) {
    result.status = LemmaStatus::InvalidUtf8;
    return result;
  }

  const WordSplitResult split = splitWords(utf8);
  if (split.status == WordSplitStatus::InvalidUtf8) {
    result.status = LemmaStatus::InvalidUtf8;
    return result;
  }
  if (split.status == WordSplitStatus::OffsetOverflow) {
    result.status = LemmaStatus::OffsetOverflow;
    return result;
  }

  result.tokens.reserve(split.tokens.size());
  // One key buffer for the whole call: normalization writes into it, so the only
  // allocations left per token are the ones that belong to the result.
  std::string keyScratch;
  for (const WordToken& token : split.tokens) {
    LemmaToken out;
    out.text = token.text;
    out.start = token.start;
    out.end = token.end;

    if (const std::string* entry = dictionary.lookup(token.text, keyScratch)) {
      out.lemma = *entry;
      out.source = LemmaSource::Dict;
    } else if (const std::string rule = restoreByRule(token.text, dictionary); !rule.empty()) {
      out.lemma = rule;
      out.source = LemmaSource::Rule;
    } else {
      // Identity keeps the surface form: no silent casing change.
      out.lemma = token.text;
      out.source = LemmaSource::Identity;
    }
    result.tokens.push_back(std::move(out));
  }
  return result;
}

}  // namespace nitro::onnx::text
