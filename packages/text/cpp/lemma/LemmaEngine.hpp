#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace nitro::onnx::text {

enum class LemmaSource { Dict, Rule, Identity };

enum class LemmaDictionaryStatus {
  Ok,
  InvalidUtf8,
  /** Missing tab, empty word or empty lemma, or a non-canonical comment. */
  InvalidLine,
  /** The same word listed twice; later entries would silently win. */
  DuplicateEntry,
};

// `lemma-en.bin`: one `word<TAB>lemma` per line, `#` comments and blank lines
// ignored (same convention as `syllable-en.bin`). Irregular forms are ordinary
// entries (`went<TAB>go`), so one map covers both the closed list and the
// dictionary, and no separate table can drift from the resource.
class LemmaDictionary {
 public:
  LemmaDictionaryStatus load(std::string_view bytes);

  bool empty() const { return entries_.empty(); }
  /**
   * Match by lookup key: NFC, then Unicode simple lowercase (base/lemma_key.hpp).
   * Both sides normalize, so `Straße` and `STRAẞE` hit the same entry while
   * `STRASSE` does not - simple mapping never expands ß to ss. Returns the
   * dictionary's lemma spelling, never the caller's normalized input.
   */
  const std::string* lookup(const std::string& word) const;

 private:
  std::unordered_map<std::string, std::string> entries_;
};

struct LemmaToken {
  std::string text;
  std::string lemma;
  int32_t start = -1;  // UTF-16 code units, half-open, in the original string
  int32_t end = -1;
  LemmaSource source = LemmaSource::Identity;
};

enum class LemmaStatus { Ok, InvalidUtf8, OffsetOverflow };

struct LemmaResult {
  LemmaStatus status = LemmaStatus::Ok;
  std::vector<LemmaToken> tokens;
};

// §5.3 chain: irregular/dictionary -> suffix rules -> identity. No POS and no
// stemming promise: `running -> run` is a target, `runner -> runn` is not.
LemmaResult lemmatize(const LemmaDictionary& dictionary, std::string_view utf8);

/** Suffix restoration on one lower-case ASCII word; empty when no rule fires. */
std::string restoreByRule(const std::string& word, const LemmaDictionary& dictionary);

}  // namespace nitro::onnx::text
