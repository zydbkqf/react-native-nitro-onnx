#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "morph/ParadigmTable.hpp"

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

// English morphology over the shipped table plus the regular rules.
//
// The honest boundary, and the reason several results here are empty:
//   - the package ships no English lexicon, only the irregular table, so a plain
//     regular word ("walk") has zero analyses - nothing in the data says it is a
//     word. Inflected regular forms ("walked") do get one rule analysis, because
//     the suffix says something even without the lexicon.
//   - generate() therefore cannot tell a typo from a valid unknown lemma. It
//     rejects input that is not a word at all (empty, non-ASCII, bad hyphen) and
//     trusts anything else; LEMMA_NOT_FOUND is a per-language capability, and
//     English cannot claim it without a word list.
class MorphEngine {
 public:
  explicit MorphEngine(ParadigmTable table) : table_(std::move(table)) {}

  const ParadigmTable& table() const { return table_; }

  // Analyses for one word, sorted by source (dict first), upos, lemma, then
  // canonical feature tuple. Empty means "no reading", never "regular word".
  std::vector<MorphAnalysis> analyzeWord(std::string_view word) const;

  // Stored or rule-generated forms for one slot. Returns [lemma] when the lemma
  // is invariant for that slot (sheep -> sheep). Throws
  //   ConfigInvalid      when the lemma is not a word (empty, non-ASCII letters),
  //   FeatureUnavailable when the slot does not exist for the pos... which cannot
  //                      happen through this signature, so it is not raised here;
  //                      the object layer maps requested UD features to slots and
  //                      raises it there.
  std::vector<std::string> generate(std::string_view lemma, MorphPos pos, MorphSlot slot) const;

 private:
  ParadigmTable table_;
};

// Feature set a stored slot implies, in canonical order.
std::vector<std::pair<std::string, std::string>> featuresForSlot(MorphSlot slot);

// UPOS implied by a pos in the table.
std::string_view uposForPos(MorphPos pos);

/** Lowercase for ASCII input only; other code points are returned unchanged. */
std::string asciiLower(std::string_view text);

}  // namespace nitro::onnx::text::morph