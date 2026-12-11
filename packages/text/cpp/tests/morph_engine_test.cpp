// Analyses and generation over the shipped table. The point of these cases is
// the boundary: what is a dictionary reading, what is a rule guess, and what gets
// no reading at all.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "TextErrors.hpp"
#include "morph/MorphEngine.hpp"

namespace {

using namespace nitro::onnx::text;
using namespace nitro::onnx::text::morph;

int failures = 0;

void fail(std::string_view what, const std::string& detail) {
  std::fprintf(stderr, "FAIL %.*s: %s\n", static_cast<int>(what.size()), what.data(), detail.c_str());
  ++failures;
}

std::string readFile(const char* path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    std::fprintf(stderr, "cannot open %s\n", path);
    std::exit(2);
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

/** "dict VERB go VerbForm=Inf" style, one per analysis, so a diff reads well. */
std::string describe(const MorphAnalysis& analysis) {
  return std::string(analysis.fromDictionary ? "dict " : "rule ") + analysis.upos + " " + analysis.lemma + " " +
         canonicalFeatureTuple(analysis);
}

void expectAnalyses(std::string_view word, const std::vector<MorphAnalysis>& actual,
                    const std::vector<std::string>& expected) {
  std::vector<std::string> described;
  described.reserve(actual.size());
  for (const auto& analysis : actual) described.push_back(describe(analysis));
  if (described == expected) return;
  std::string detail = "\"" + std::string(word) + "\"\n  got:";
  for (const auto& line : described) detail += "\n    " + line;
  detail += "\n  want:";
  for (const auto& line : expected) detail += "\n    " + line;
  fail("analyses", detail);
}

void expectForms(std::string_view what, const std::vector<std::string>& actual,
                 const std::vector<std::string>& expected) {
  if (actual == expected) return;
  std::string detail = "got:";
  for (const auto& form : actual) detail += " [" + form + "]";
  detail += " want:";
  for (const auto& form : expected) detail += " [" + form + "]";
  fail(what, detail);
}

}  // namespace

int main() {
  const MorphEngine engine(ParadigmTable::parse(readFile(NITRO_ONNX_TEXT_PARADIGM_BIN)));

  // --- base forms the table knows -------------------------------------------
  expectAnalyses("go", engine.analyzeWord("go"), {"dict VERB go VerbForm=Inf"});
  expectAnalyses("mouse", engine.analyzeWord("mouse"), {"dict NOUN mouse Number=Sing"});
  expectAnalyses("good", engine.analyzeWord("good"), {"dict ADJ good "});

  // --- inflected forms the table stores -------------------------------------
  expectAnalyses("went", engine.analyzeWord("went"), {"dict VERB go Tense=Past;VerbForm=Fin"});
  expectAnalyses("gone", engine.analyzeWord("gone"), {"dict VERB go Tense=Past;VerbForm=Part"});
  expectAnalyses("mice", engine.analyzeWord("mice"), {"dict NOUN mouse Number=Plur"});
  expectAnalyses("better", engine.analyzeWord("better"),
                 {"dict ADJ good Degree=Cmp", "dict ADJ well Degree=Cmp"});
  // Same surface form, two slots: the feature tuple breaks the tie, and Fin sorts
  // before Part so the order is the same on every platform.
  // "read" is also its own base form, so the table contributes three readings.
  expectAnalyses("read", engine.analyzeWord("read"),
                 {"dict VERB read Tense=Past;VerbForm=Fin", "dict VERB read Tense=Past;VerbForm=Part",
                  "dict VERB read VerbForm=Inf"});
  // "sheep" is its own plural. Both readings are real, so both are returned.
  expectAnalyses("sheep", engine.analyzeWord("sheep"),
                 {"dict NOUN sheep Number=Plur", "dict NOUN sheep Number=Sing"});
  // Case folding: the table is lowercase, the input need not be.
  expectAnalyses("Went", engine.analyzeWord("Went"), {"dict VERB go Tense=Past;VerbForm=Fin"});

  // --- rule readings ---------------------------------------------------------
  expectAnalyses("walked", engine.analyzeWord("walked"),
                 {"rule VERB walk Tense=Past;VerbForm=Fin", "rule VERB walk Tense=Past;VerbForm=Part"});
  expectAnalyses("walking", engine.analyzeWord("walking"), {"rule VERB walk VerbForm=Ger"});
  expectAnalyses("cats", engine.analyzeWord("cats"),
                 {"rule NOUN cat Number=Plur", "rule VERB cat Number=Sing;Person=3;Tense=Pres;VerbForm=Fin"});
  // "class" must not lose its s: the rule refuses "ss".
  expectAnalyses("class", engine.analyzeWord("class"), {});

  // --- no data means no reading ---------------------------------------------
  // A plain regular word has no analysis: nothing shipped says it is a word, and
  // inventing upos X for it would turn "unknown" into a claim.
  expectAnalyses("walk", engine.analyzeWord("walk"), {});
  expectAnalyses("xyzzy", engine.analyzeWord("xyzzy"), {});
  expectAnalyses("", engine.analyzeWord(""), {});
  expectAnalyses("左边", engine.analyzeWord("左边"), {});
  expectAnalyses("go2", engine.analyzeWord("go2"), {});

  // --- generation ------------------------------------------------------------
  expectForms("go/Past", engine.generate("go", MorphPos::Verb, MorphSlot::Past), {"went"});
  expectForms("be/Past", engine.generate("be", MorphPos::Verb, MorphSlot::Past), {"was", "were"});
  expectForms("far/Cmp", engine.generate("far", MorphPos::Adjective, MorphSlot::Cmp),
              {"farther", "further"});
  // Known lemma, slot not stored -> rules. "going" is not an exception.
  expectForms("go/PresPart", engine.generate("go", MorphPos::Verb, MorphSlot::PresPart), {"going"});
  // Invariant: the stored plural is the lemma itself, and that is an answer, not
  // a missing value.
  expectForms("sheep/Plural", engine.generate("sheep", MorphPos::Noun, MorphSlot::Plural), {"sheep"});
  expectForms("fish/Plural", engine.generate("fish", MorphPos::Noun, MorphSlot::Plural), {"fish"});
  // Unknown but well-formed lemma: the rules are trusted, because no lexicon
  // ships to contradict them (documented limitation, not an oversight).
  expectForms("glorp/Past", engine.generate("glorp", MorphPos::Verb, MorphSlot::Past), {"glorped"});
  expectForms("quiz/Plural", engine.generate("quiz", MorphPos::Noun, MorphSlot::Plural), {"quizzes"});
  expectForms("hero/Plural", engine.generate("hero", MorphPos::Noun, MorphSlot::Plural), {"heroes"});

  // --- generate rejects non-words -------------------------------------------
  const auto expectConfigInvalid = [&engine](std::string_view what, std::string_view lemma) {
    try {
      (void)engine.generate(lemma, MorphPos::Verb, MorphSlot::Past);
    } catch (const TextException& error) {
      if (error.code() == TextErrorCode::ConfigInvalid) return;
      fail(what, std::string("wrong code: ") + error.what());
      return;
    }
    fail(what, "accepted a non-word");
  };
  expectConfigInvalid("empty lemma", "");
  expectConfigInvalid("digit lemma", "go2");
  expectConfigInvalid("cyrillic lemma", "идти");
  expectConfigInvalid("leading hyphen", "-go");

  if (failures != 0) {
    std::fprintf(stderr, "morph_engine_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("morph_engine_test: OK\n");
  return 0;
}