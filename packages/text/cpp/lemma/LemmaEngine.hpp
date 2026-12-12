#pragma once

#include <cstddef>
#include <optional>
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
  /**
   * Parses the whole file before touching this object: a rejected file leaves
   * the dictionary exactly as it was, entries and digest together. The
   * alternative - clearing on failure - would make a failed reload look like
   * "never loaded" and invite callers to swallow the error and carry on with an
   * empty lookup table.
   */
  LemmaDictionaryStatus load(std::string_view bytes);

  /**
   * True only after a successful load. An empty file loads successfully and
   * `empty()` is then true; a dictionary that was never loaded is also empty,
   * which is why the two questions are separate members.
   */
  bool loaded() const { return loaded_; }
  bool empty() const { return entries_.empty(); }
  /** Lowercase hex of the bytes that were loaded; empty before a successful load. */
  const std::string& digest() const { return digest_; }
  /**
   * Match by lookup key: NFC, then Unicode simple lowercase (base/lemma_key.hpp).
   * Both sides normalize, so `Straße` and `STRAẞE` hit the same entry while
   * `STRASSE` does not - simple mapping never expands ß to ss. Returns the
   * dictionary's lemma spelling, never the caller's normalized input.
   */
  const std::string* lookup(std::string_view word) const;
  /**
   * Same answer, but the normalized key is written into `keyScratch` instead of a
   * per-call string. `keyScratch` belongs to the caller, so this stays a const
   * method on a dictionary that several threads may share: a loop over tokens
   * reuses one buffer, and no state moves into the object.
   */
  const std::string* lookup(std::string_view word, std::string& keyScratch) const;

 private:
  std::unordered_map<std::string, std::string> entries_;
  std::string digest_;
  bool loaded_ = false;
};

// What a caller must compare before comparing lemmas across two devices
// (P2-gaps §9.4). Two runs can disagree for reasons the lemmas themselves never
// reveal: a different mapping table, a different dictionary file.
struct LemmaIndexInfo {
  /** Literal, not prose: the order NFC -> lowercase is a contract. */
  std::string normalizationOrder = "nfc-then-lower";
  std::string unicodeVersion;
  std::string lowercaseMappingDigest;
  /** SHA-256 of the loaded bytes. The file is the artifact, not the entry set. */
  std::string dictionaryDigest;
  /** First 16 hex characters over the fields above. */
  std::string indexRevision;
  /**
   * Always true once there is an identity: this dictionary *is* the word list, so
   * a lemmatizer cannot be in the "table, no list" state the inflector can be in.
   * Carried as a field anyway, because `LexiconIndexInfo` is one type for both
   * objects and a per-object default would be a silent disagreement.
   */
  bool headwordList = true;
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

/**
 * Index identity for a loaded dictionary; all digests are lowercase hex.
 * Returns nullopt for a dictionary that never loaded: there is nothing to
 * identify, and a revision for an empty table would compare equal across
 * devices that in fact have no table at all.
 */
std::optional<LemmaIndexInfo> describeLemmaIndex(const LemmaDictionary& dictionary);

/** Suffix restoration on one lower-case ASCII word; empty when no rule fires. */
std::string restoreByRule(const std::string& word, const LemmaDictionary& dictionary);

}  // namespace nitro::onnx::text
