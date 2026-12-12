#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "morph/ParadigmTable.hpp"
#include "morph/WordLexicon.hpp"

namespace nitro::onnx::text::morph {

// One candidate reading of a surface form. `features` is an ordered vector, not
// a map: the canonical tuple (name=value joined by ';', names in byte order) is
// both the wire shape and the last sort key, and a map would make the ordering
// depend on the container.
struct MorphAnalysis {
  std::string lemma;
  std::string upos;  // UD UPOS name: "NOUN", "VERB", "ADJ"
  std::vector<std::pair<std::string, std::string>> features;
  bool fromDictionary = false;
};

// Canonical feature tuple: names sorted, "Name=Value" joined by ';', empty set is
// "". Exposed because two analyses can tie on source, upos and lemma, and the
// tie-break has to be the same on every platform and every build.
std::string canonicalFeatureTuple(const MorphAnalysis& analysis);

// One form in a paradigm: the surface and the slot it fills.
struct ParadigmForm {
  std::string form;
  std::vector<std::pair<std::string, std::string>> features;
  bool fromDictionary = false;
};

// The inflection table of one lemma under one POS.
//
// `fromDictionary` is the *basis*, not a per-form property: it says whether the
// table backs this (lemma, pos) at all. A lemma the table does not know still
// gets a rule entry, because the rules can fill every slot; what it does not get
// is the claim that it is a word of that class. Each form carries its own
// `fromDictionary` for the slot-level merge.
struct ParadigmEntry {
  std::string upos;
  bool fromDictionary = false;
  std::vector<ParadigmForm> forms;
};

// English morphology over the shipped table plus the regular rules.
//
// The honest boundary, and the reason several results here are empty:
//   - the table carries the irregular forms only. With no lexicon, a plain regular
//     word ("walk") has zero analyses - nothing in the data says it is a word.
//     Inflected regular forms ("walked") do get one rule analysis, because the
//     suffix says something even without the lexicon.
//   - when a lexicon is supplied, it decides the one question the suffixes cannot:
//     whether a competing spelling is a word at all ("focus" against "focuse").
//     It never invents analyses for plain words - that would be a different
//     capability, and a headword list cannot tell a noun from a verb.
//   - generate() therefore cannot tell a typo from a valid unknown lemma. It
//     rejects input that is not a word at all (empty, non-ASCII, bad hyphen) and
//     trusts anything else; LEMMA_NOT_FOUND is a per-language capability, and
//     English cannot claim it without a word list.
class MorphEngine {
 public:
  explicit MorphEngine(ParadigmTable table, std::shared_ptr<const WordLexicon> lexicon = nullptr)
      : table_(std::move(table)), lexicon_(std::move(lexicon)) {}

  const ParadigmTable& table() const { return table_; }

  /** `nullptr` when the build or the caller supplied no word list. */
  const WordLexicon* lexicon() const { return lexicon_.get(); }

  // Analyses for one word, sorted by source (dict first), upos, lemma, then
  // canonical feature tuple. Empty means "no reading", never "regular word".
  std::vector<MorphAnalysis> analyzeWord(std::string_view word) const;

  // Stored or rule-generated forms for one slot. Returns [lemma] when the lemma
  // is invariant for that slot (sheep -> sheep). Throws
  //   ConfigInvalid      when the lemma is not a word (empty, non-ASCII letters),
  //   FeatureUnavailable when the slot cannot be answered from the data. Today that
  //                      is adjective Cmp/Sup for a lemma the table does not
  //                      compare: -er/-est turn on syllable count and stress, and
  //                      "beautifuler" is worse than an honest refusal. `paradigm()`
  //                      omits the ADJ entry in exactly those cases, so the two
  //                      entry points agree on what this build knows.
  std::vector<std::string> generate(std::string_view lemma, MorphPos pos, MorphSlot slot) const;

  // Whole table for one lemma, one entry per pos, in Noun/Verb/Adjective order.
  //
  // Merged per slot, not per form: a stored "went" suppresses the rule's "goed"
  // for Past, and the slot the table leaves alone ("going") is filled by the
  // rules. Empty means the string is not a lemma this build can describe: a
  // surface the table already assigns as an inflection ("better", "leaves") and a
  // non-word are both empty / CONFIG_INVALID rather than an invented paradigm.
  // Adjectives are only reported when the table has them: comparative rules need
  // syllable and stress information the spelling does not carry.
  std::vector<ParadigmEntry> paradigm(std::string_view lemma) const;

 private:
  ParadigmTable table_;
  std::shared_ptr<const WordLexicon> lexicon_;
};

// Identity of the index an inflector instance answers from.
//
// Pure, and that is the point: the two combinations - a paradigm table alone and
// a table plus the packaged headword list - are what a caller cannot tell apart by
// looking at `indexInfo()` unless the identity says so. `headwordList` is that
// statement, and having both branches reachable without a phone is what keeps it
// honest. The Nitro layer only copies the fields out.
struct InflectorIndexIdentity {
  /** Literal, not prose: the order NFC -> lowercase is a contract. */
  std::string normalizationOrder;
  std::string unicodeVersion;
  std::string lowercaseMappingDigest;
  std::string dictionaryDigest;
  /** First 16 hex characters over the fields above. */
  std::string indexRevision;
  /** False means the table alone: the tie-break ran without a headword list. */
  bool headwordList = false;
};

// `lexiconDigest` is empty when no headword list is in use. The digest join still
// runs in both cases, so a table-only identity and a table+list identity cannot
// share a revision - the flag describes the identity, it does not create it.
InflectorIndexIdentity describeInflectorIndex(std::string_view tableDigest,
                                             std::string_view lexiconDigest);

// Feature set a stored slot implies, in canonical order.
std::vector<std::pair<std::string, std::string>> featuresForSlot(MorphSlot slot);

// UPOS implied by a pos in the table.
std::string_view uposForPos(MorphPos pos);

/** Lowercase for ASCII input only; other code points are returned unchanged. */
std::string asciiLower(std::string_view text);

}  // namespace nitro::onnx::text::morph