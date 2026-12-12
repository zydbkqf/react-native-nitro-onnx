#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>

#include "morph/WordLexicon.hpp"

namespace nitro::onnx::text::morph {

// The headword list of a Hunspell `.dic` file, as a membership set.
//
// Only what the tie-break needs: "is 'focus' a word?" not "what flags does it
// carry". Affix rules are not interpreted, so an inflected form that exists only
// as `word/FLAGS` is not a headword - which is the right answer here, because the
// candidates being compared are lemmas, not surfaces.
//
// Reading happens in one pass over the bytes, and the bytes are the packaged
// `dict/en/en_US.dic` (552 KB, 49,133 usable headwords), so a parse costs one
// allocation-per-word set build and no affix machinery.
class DicWordLexicon final : public WordLexicon {
 public:
  // `nullptr` when the bytes hold no headword at all: that is a broken or empty
  // file, and a caller that silently carried on would attribute every wrong
  // answer to the rules instead of to the data.
  static std::shared_ptr<const DicWordLexicon> fromDicBytes(std::string_view bytes);

  bool contains(std::string_view word) const override { return words_.find(word) != words_.end(); }

  size_t size() const { return words_.size(); }

 private:
  DicWordLexicon() = default;

  // Heterogeneous lookup: the question arrives as a string_view into a candidate
  // the caller already owns, and copying it per lookup would allocate on the path
  // that runs for every ambiguous surface.
  struct TransparentHash {
    using is_transparent = void;
    size_t operator()(std::string_view text) const { return std::hash<std::string_view>{}(text); }
  };

  std::unordered_set<std::string, TransparentHash, std::equal_to<>> words_;
};

}  // namespace nitro::onnx::text::morph