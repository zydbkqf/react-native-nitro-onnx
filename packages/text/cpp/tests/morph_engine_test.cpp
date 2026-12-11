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

/** "VERB dict: go(VerbForm=Inf,dict) went(...)" - one line per POS entry. */
std::vector<std::string> describeParadigm(const std::vector<ParadigmEntry>& entries) {
  std::vector<std::string> out;
  out.reserve(entries.size());
  for (const auto& entry : entries) {
    std::string line = entry.upos + (entry.fromDictionary ? " dict:" : " rule:");
    for (const auto& form : entry.forms) {
      MorphAnalysis tuple;
      tuple.lemma = form.form;
      tuple.upos = entry.upos;
      tuple.features = form.features;
      line += " " + form.form + "(" + canonicalFeatureTuple(tuple) + "," +
              (form.fromDictionary ? "dict" : "rule") + ")";
    }
    out.push_back(std::move(line));
  }
  return out;
}

void expectParadigm(std::string_view lemma, const std::vector<ParadigmEntry>& actual,
                    const std::vector<std::string>& expected) {
  if (describeParadigm(actual) == expected) return;
  std::string detail = "\"" + std::string(lemma) + "\"\n  got:";
  for (const auto& line : describeParadigm(actual)) detail += "\n    " + line;
  detail += "\n  want:";
  for (const auto& line : expected) detail += "\n    " + line;
  fail("paradigm", detail);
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

  // --- the rules run next to a dictionary hit --------------------------------
  // The table covers axis, and says nothing about ax or axe; suppressing the
  // whole rule pass because one lemma matched lost both of them.
  expectAnalyses("axes", engine.analyzeWord("axes"),
                 {"dict NOUN axis Number=Plur", "rule NOUN ax Number=Plur", "rule NOUN axe Number=Plur",
                  "rule VERB ax Number=Sing;Person=3;Tense=Pres;VerbForm=Fin",
                  "rule VERB axe Number=Sing;Person=3;Tense=Pres;VerbForm=Fin"});
  expectAnalyses("leaves", engine.analyzeWord("leaves"),
                 {"dict NOUN leaf Number=Plur", "rule NOUN leave Number=Plur",
                  "rule VERB leave Number=Sing;Person=3;Tense=Pres;VerbForm=Fin"});

  // --- spelling tie-breaks ---------------------------------------------------
  // Regenerating the surface is necessary, not sufficient: "cutt" regenerates
  // "cutting" and "carri" regenerates "carried", so the candidate needs a second
  // filter. These six cases are the ones the contract names.
  expectAnalyses("cutting", engine.analyzeWord("cutting"), {"rule VERB cut VerbForm=Ger"});
  expectAnalyses("stopping", engine.analyzeWord("stopping"), {"rule VERB stop VerbForm=Ger"});
  expectAnalyses("carried", engine.analyzeWord("carried"),
                 {"rule VERB carry Tense=Past;VerbForm=Fin", "rule VERB carry Tense=Past;VerbForm=Part"});
  // "died": "di" regenerates it as well, and the trailing-e rule must not prefer
  // the shorter spelling here.
  expectAnalyses("died", engine.analyzeWord("died"),
                 {"rule VERB die Tense=Past;VerbForm=Fin", "rule VERB die Tense=Past;VerbForm=Part"});
  expectAnalyses("dying", engine.analyzeWord("dying"), {"rule VERB die VerbForm=Ger"});
  expectAnalyses("lying", engine.analyzeWord("lying"), {"rule VERB lie VerbForm=Ger"});
  // "fall"/"kill" never double, so the stripped stem is already the answer; the
  // "falle"/"kille" variant used to outrank it on penalty and leave nothing.
  expectAnalyses("falling", engine.analyzeWord("falling"), {"rule VERB fall VerbForm=Ger"});
  expectAnalyses("killing", engine.analyzeWord("killing"), {"rule VERB kill VerbForm=Ger"});
  expectAnalyses("buzzing", engine.analyzeWord("buzzing"), {"rule VERB buzz VerbForm=Ger"});
  expectForms("fall/PresPart", engine.generate("fall", MorphPos::Verb, MorphSlot::PresPart),
              {"falling"});
  expectForms("pass/PresPart", engine.generate("pass", MorphPos::Verb, MorphSlot::PresPart),
              {"passing"});
  expectForms("buzz/PresPart", engine.generate("buzz", MorphPos::Verb, MorphSlot::PresPart),
              {"buzzing"});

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

  // --- paradigm(): slot-level merge -----------------------------------------
  // "go" is a verb the table knows, so the basis is dict; the two slots it does
  // not store are filled by the rules and say so, and the noun reading is only
  // derivable, so its basis is rule.
  expectParadigm("go", engine.paradigm("go"),
                 {"NOUN rule: go(Number=Sing,rule) gos(Number=Plur,rule)",
                  "VERB dict: go(VerbForm=Inf,dict) went(Tense=Past;VerbForm=Fin,dict) "
                  "gone(Tense=Past;VerbForm=Part,dict) going(VerbForm=Ger,rule) "
                  "goes(Number=Sing;Person=3;Tense=Pres;VerbForm=Fin,rule)"});
  // Syncretic verbs: one surface, three slots, and the rules fill the other two.
  expectParadigm("cut", engine.paradigm("cut"),
                 {"NOUN rule: cut(Number=Sing,rule) cuts(Number=Plur,rule)",
                  "VERB dict: cut(VerbForm=Inf,dict) cut(Tense=Past;VerbForm=Fin,dict) "
                  "cut(Tense=Past;VerbForm=Part,dict) cutting(VerbForm=Ger,rule) "
                  "cuts(Number=Sing;Person=3;Tense=Pres;VerbForm=Fin,rule)"});
  // Adjectives are only reported when the table has them: "walk" must not answer
  // with "walker"/"walkest".
  expectParadigm("good", engine.paradigm("good"),
                 {"NOUN rule: good(Number=Sing,rule) goods(Number=Plur,rule)",
                  "VERB rule: good(VerbForm=Inf,rule) gooded(Tense=Past;VerbForm=Fin,rule) "
                  "gooded(Tense=Past;VerbForm=Part,rule) gooding(VerbForm=Ger,rule) "
                  "goods(Number=Sing;Person=3;Tense=Pres;VerbForm=Fin,rule)",
                  "ADJ dict: good(,dict) better(Degree=Cmp,dict) best(Degree=Sup,dict)"});
  // A surface the table assigns as an inflection is not a lemma.
  expectParadigm("better", engine.paradigm("better"), {});
  expectParadigm("went", engine.paradigm("went"), {});
  expectParadigm("leaves", engine.paradigm("leaves"), {});

  // The two entry points must agree slot by slot; that is the property a caller
  // relies on when it switches between them.
  {
    const auto generated = engine.generate("go", MorphPos::Verb, MorphSlot::Past);
    bool found = false;
    for (const auto& entry : engine.paradigm("go")) {
      for (const auto& form : entry.forms) {
        MorphAnalysis tuple;
        tuple.lemma = form.form;
        tuple.upos = entry.upos;
        tuple.features = form.features;
        if (canonicalFeatureTuple(tuple) != "Tense=Past;VerbForm=Fin") continue;
        found = true;
        if (generated.size() != 1 || generated[0] != form.form) {
          fail("paradigm agrees with generate", "go/Past: paradigm " + form.form);
        }
      }
    }
    if (!found) fail("paradigm agrees with generate", "go has no Past form");
  }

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