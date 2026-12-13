#pragma once

#include <cstddef>
#include <functional>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nitro::onnx::text {

enum class SpellDatasetStatus {
  Ok,
  InvalidUtf8,
  /** Wrong field count, empty field or a malformed number. */
  InvalidLine,
  DuplicateEntry,
};

enum class SpellErrorType { Homophone = 0, Shape = 1, Word = 2 };

/** §5.7: higher priority wins when one candidate comes from several paths. */
int spellErrorPriority(SpellErrorType type);
bool spellTypeFromName(std::string_view name, SpellErrorType* out);
const char* spellTypeName(SpellErrorType type);

// `lexicon-zh.bin`: one `word<ws>freq[<ws>tag]` per line, `#` comments, blank
// lines ignored. `<ws>` is a run of spaces or tabs; the optional third field is
// a part-of-speech tag and is ignored. Frequencies are positive integers; the
// total feeds `log10(freq/total)`. The bundled lexicon is jieba's
// `dict/jieba/jieba.dict.utf8`, which is why the tag column is tolerated.
struct SpellLexicon {
  std::unordered_map<std::string, double> frequency;
  double total = 0;

  SpellDatasetStatus load(std::string_view bytes);
};

// `confusion-zh-hans.bin`: `type<TAB>from<TAB>to<TAB>weight`. `type` is
// `homophone` / `shape` / `word`; single-code-point rows are character
// confusions, longer rows are word-level common errors. Weight must be finite
// and positive; `wMax` is tracked per type because §5.7 normalises inside the
// category.
struct SpellConfusion {
  struct Entry {
    std::string from;
    std::string to;
    SpellErrorType type = SpellErrorType::Homophone;
    double weight = 0;
    /** Code points in `from`; a replacement never changes the length. */
    size_t width = 0;
  };

  std::unordered_map<std::string, std::vector<Entry>> bySource;
  double maxWeight[3] = {1, 1, 1};

  SpellDatasetStatus load(std::string_view bytes);
};

// `pinyin.bin`: one `char<TAB>syllable` per line. A syllable is ASCII letters
// with an optional tone digit (`zhong1`). Entries must be single code points;
// the tone digit is stripped for near-homophones.
struct SpellPinyin {
  std::unordered_map<std::string, std::string> byChar;  // key: UTF-8 of one code point
  std::unordered_map<std::string, std::string> byToneFree;
  /** tone-free syllable -> every character that reads it (近音 pool). */
  std::unordered_map<std::string, std::vector<std::string>> groups;

  SpellDatasetStatus load(std::string_view bytes);

  /** Homophone/near-homophone pool for one character, or null. */
  const std::vector<std::string>* groupOf(const std::string& character) const;
};

struct SpellCandidate {
  std::string text;
  double score = 0;
};

struct CjkSpellSuggestion {
  int32_t start = -1;  // UTF-16 half-open in the original text
  int32_t end = -1;
  std::string original;
  std::vector<SpellCandidate> candidates;
  SpellErrorType errorType = SpellErrorType::Homophone;
  double score = 0;
};

enum class SpellStatus { Ok, InvalidUtf8, EmptyText };

struct SpellResult {
  SpellStatus status = SpellStatus::Ok;
  std::vector<CjkSpellSuggestion> suggestions;
};

// Optional third ranking term (§5.7). Callbacks keep this library independent
// of the n-gram implementation: the Nitro layer binds its tokenizer and scorer.
struct SpellNgramScorer {
  std::function<std::vector<std::string>(std::string_view)> tokenize;
  std::function<float(const std::vector<std::string>&, const std::vector<std::string>&)> score;
  /** `order - 1`: how many left tokens the history keeps. */
  size_t window = 0;
};

// §5.7 three stages, kept separate so the ordering rules are testable without
// any n-gram backend: generate -> filter by lexicon/width -> rank. Passing
// `ngram` adds the context term; omitting it is exactly `ranking: 'lexicon'`.
//
// A homophone is only a candidate for a span that is suspect on its own: a
// curated confusion row, a character the lexicon does not know, or a
// four-character span that becomes a word after one homophone swap. Proposing
// every homophone of every character would report ordinary prose once per
// character - almost every character has a homophone - so `check` never does
// that; the pinyin table refines suspects, it does not create them.
SpellResult checkCjkSpell(const SpellLexicon& lexicon, const SpellConfusion& confusion,
                          const SpellPinyin* pinyin, std::string_view utf8,
                          size_t maxCandidates, const SpellNgramScorer* ngram = nullptr);

}  // namespace nitro::onnx::text
