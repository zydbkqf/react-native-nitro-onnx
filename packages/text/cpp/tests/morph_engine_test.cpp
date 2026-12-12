// Analyses and generation over the shipped table. The point of these cases is
// the boundary: what is a dictionary reading, what is a rule guess, and what gets
// no reading at all.
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <functional>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "TextErrors.hpp"
#include "morph/MorphEngine.hpp"
#include "morph/WordLexicon.hpp"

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

// A lexicon small enough to read in the test: the real one is 49k headwords and
// would make these cases depend on the shipped data instead of on the tie-break.
class WordSet final : public WordLexicon {
 public:
  WordSet(std::initializer_list<std::string_view> words) {
    for (const std::string_view word : words) words_.emplace(word);
  }
  bool contains(std::string_view word) const override { return words_.count(std::string(word)) != 0; }

 private:
  std::set<std::string> words_;
};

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

/** A call that must refuse, with FEATURE_UNAVAILABLE and not some other code. */
void expectFeatureUnavailable(std::string_view what, const std::function<void()>& call) {
  try {
    call();
    fail(what, "the call returned instead of refusing");
  } catch (const TextException& error) {
    if (error.code() == TextErrorCode::FeatureUnavailable) return;
    fail(what, std::string("wrong code: ") + textErrorCodeName(error.code()));
  }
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

// Every slot a paradigm lists must hold exactly the forms generate() answers for
// that slot, and every slot the pos has must be listed: the contract is per slot,
// so it has to be checked per slot rather than on one hand-picked case.
void expectParadigmMatchesGenerate(const MorphEngine& engine, std::string_view lemma) {
  const std::vector<ParadigmEntry> entries = engine.paradigm(lemma);
  int compared = 0;
  for (const MorphPos pos : {MorphPos::Noun, MorphPos::Verb, MorphPos::Adjective}) {
    const std::string upos(uposForPos(pos));
    const ParadigmEntry* entry = nullptr;
    for (const auto& candidate : entries) {
      if (candidate.upos == upos) entry = &candidate;
    }
    // Adjectives are only reported when the table backs them (comparison needs
    // syllable and stress data the spelling lacks), so a missing ADJ entry is the
    // documented shape - but generate() has to refuse those slots for the same
    // reason instead of answering "beautifuler". A missing NOUN or VERB entry is a
    // disagreement.
    if (entry == nullptr) {
      if (pos != MorphPos::Adjective) fail("paradigm covers pos", std::string(lemma) + " has no " + upos);
      for (const MorphSlot slot : {MorphSlot::Cmp, MorphSlot::Sup}) {
        ++compared;
        try {
          const std::vector<std::string> invented = engine.generate(lemma, pos, slot);
          std::string detail = std::string(lemma) + "/" + upos + " slot " + std::to_string(static_cast<int>(slot)) +
                               " is not in the table but generate() answered:";
          for (const auto& form : invented) detail += " [" + form + "]";
          fail("generate refuses what paradigm omits", detail);
        } catch (const TextException& error) {
          if (error.code() != TextErrorCode::FeatureUnavailable) {
            fail("generate refuses what paradigm omits",
                 std::string(lemma) + " raised a different code than FEATURE_UNAVAILABLE");
          }
        }
      }
      continue;
    }
    for (int index = 0; index <= static_cast<int>(MorphSlot::Sup); ++index) {
      const auto slot = static_cast<MorphSlot>(index);
      if (!posHasSlot(pos, slot)) continue;
      std::vector<std::string> listed;
      for (const auto& form : entry->forms) {
        if (form.features == featuresForSlot(slot)) listed.push_back(form.form);
      }
      std::vector<std::string> generated = engine.generate(lemma, pos, slot);
      ++compared;
      std::sort(listed.begin(), listed.end());
      std::sort(generated.begin(), generated.end());
      if (listed == generated) continue;
      std::string detail = std::string(lemma) + "/" + upos + " slot " + std::to_string(index) + " paradigm:";
      for (const auto& form : listed) detail += " [" + form + "]";
      detail += " generate:";
      for (const auto& form : generated) detail += " [" + form + "]";
      fail("paradigm agrees with generate", detail);
    }
  }
  // A sweep that compared nothing would pass for the wrong reason.
  if (compared == 0) fail("paradigm sweep is empty", std::string(lemma));
}

// The inflector answers from one file or two, and only the identity can say which.
// Both branches are decided here so neither needs a device to exercise.
void testIndexIdentity() {
  const std::string table = std::string(64, 'a');
  const std::string list = std::string(64, 'b');

  const InflectorIndexIdentity alone = describeInflectorIndex(table, "");
  const InflectorIndexIdentity withList = describeInflectorIndex(table, list);

  if (alone.headwordList) fail("table-only identity has no headword list", "");
  if (!withList.headwordList) fail("table+list identity says it has one", "");
  if (alone.dictionaryDigest == withList.dictionaryDigest) {
    fail("the list changes the dictionary digest", alone.dictionaryDigest);
  }
  if (alone.indexRevision == withList.indexRevision) {
    fail("the list changes the revision", alone.indexRevision);
  }
  // The rest of the identity is the same table: only the word list moved.
  if (alone.normalizationOrder != withList.normalizationOrder ||
      alone.unicodeVersion != withList.unicodeVersion ||
      alone.lowercaseMappingDigest != withList.lowercaseMappingDigest) {
    fail("both identities agree on the mapping", alone.normalizationOrder);
  }
  if (alone.indexRevision.size() != 16) fail("revision is shortened for log lines", alone.indexRevision);

  // Same inputs, same answer: an identity that drifted between two loads would
  // make the revision useless for comparing devices.
  const InflectorIndexIdentity again = describeInflectorIndex(table, list);
  if (again.indexRevision != withList.indexRevision) fail("identity is stable", again.indexRevision);

  // The revision still covers the digest: change the table, the revision follows
  // even though the flag does not move.
  const InflectorIndexIdentity otherTable = describeInflectorIndex(std::string(64, 'c'), list);
  if (otherTable.indexRevision == withList.indexRevision) fail("table change moves the revision", "");
  if (!otherTable.headwordList) fail("a different table keeps the flag", "");
}

}  // namespace

int main() {
  const MorphEngine engine(ParadigmTable::parse(readFile(NITRO_ONNX_TEXT_PARADIGM_BIN)));

  // --- base forms the table knows -------------------------------------------
  testIndexIdentity();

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

  // A real trailing "e" is not a spelling artifact. "us"/"los"/"rais"/"choos"/"leav"
  // regenerate "using"/"losing"/"raising"/"choosing"/"leaving" just as well as the
  // stems do, so "the trimmed spelling regenerates too" cannot be the whole test:
  // it kept the stem that no word has and dropped the one that is the answer.
  expectAnalyses("using", engine.analyzeWord("using"), {"rule VERB use VerbForm=Ger"});
  expectAnalyses("losing", engine.analyzeWord("losing"), {"rule VERB lose VerbForm=Ger"});
  expectAnalyses("closing", engine.analyzeWord("closing"), {"rule VERB close VerbForm=Ger"});
  expectAnalyses("raising", engine.analyzeWord("raising"), {"rule VERB raise VerbForm=Ger"});
  expectAnalyses("leaving", engine.analyzeWord("leaving"), {"rule VERB leave VerbForm=Ger"});
  expectAnalyses("choosing", engine.analyzeWord("choosing"), {"rule VERB choose VerbForm=Ger"});
  // The same tie on the past side: "hop" doubles into "hopped", so only "hope"
  // regenerates "hoped"; "mak" doubles into "makking", so only "make".
  expectAnalyses("hoped", engine.analyzeWord("hoped"),
                 {"rule VERB hope Tense=Past;VerbForm=Fin", "rule VERB hope Tense=Past;VerbForm=Part"});
  expectAnalyses("making", engine.analyzeWord("making"), {"rule VERB make VerbForm=Ger"});
  // And the pair must still resolve the other way when the stem is the answer:
  // "walked" is not "walke", "cutting" is not "cutte".
  expectAnalyses("walked", engine.analyzeWord("walked"),
                 {"rule VERB walk Tense=Past;VerbForm=Fin", "rule VERB walk Tense=Past;VerbForm=Part"});

  // --- the headword list decides what shape cannot ---------------------------
  // "focusing"/"biasing" are the pairs the shape test cannot split: both spellings
  // regenerate the surface and both end like a stem. Only the list knows "focuse"
  // is not a word. Small hand-written list, so the case does not move with en_US.
  {
    const MorphEngine listed(ParadigmTable::parse(readFile(NITRO_ONNX_TEXT_PARADIGM_BIN)),
                             std::make_shared<const WordSet>(std::initializer_list<std::string_view>{
                                 "focus", "bias", "abate", "create", "code", "cod", "bell", "belle"}));
    expectAnalyses("focusing", listed.analyzeWord("focusing"), {"rule VERB focus VerbForm=Ger"});
    expectAnalyses("biasing", listed.analyzeWord("biasing"), {"rule VERB bias VerbForm=Ger"});
    expectAnalyses("abating", listed.analyzeWord("abating"), {"rule VERB abate VerbForm=Ger"});
    expectAnalyses("creating", listed.analyzeWord("creating"), {"rule VERB create VerbForm=Ger"});
    expectAnalyses("focusing", engine.analyzeWord("focusing"), {"rule VERB focuse VerbForm=Ger"});
    // Both spellings are words: the list has nothing to say, and the shape test
    // keeps the longer one - a real cost, pinned so it cannot drift unnoticed.
    // "coding" is not that case: "cod" doubles into "codding", so it never reaches
    // the tie-break and "code" wins on regeneration alone.
    expectAnalyses("coding", listed.analyzeWord("coding"), {"rule VERB code VerbForm=Ger"});
    expectAnalyses("belled", listed.analyzeWord("belled"),
                   {"rule VERB belle Tense=Past;VerbForm=Fin", "rule VERB belle Tense=Past;VerbForm=Part"});
    // A list that deliberately omits a real spelling must not remove it: en_US has
    // "ax" and no "axe", and "axes" keeps both because the shape test kept both.
    const MorphEngine american(ParadigmTable::parse(readFile(NITRO_ONNX_TEXT_PARADIGM_BIN)),
                               std::make_shared<const WordSet>(
                                   std::initializer_list<std::string_view>{"axis", "ax"}));
    expectAnalyses("axes", american.analyzeWord("axes"),
                   {"dict NOUN axis Number=Plur", "rule NOUN ax Number=Plur",
                    "rule NOUN axe Number=Plur",
                    "rule VERB ax Number=Sing;Person=3;Tense=Pres;VerbForm=Fin",
                    "rule VERB axe Number=Sing;Person=3;Tense=Pres;VerbForm=Fin"});
    // The list only breaks ties; it never produces a reading of its own. "walk" is
    // a word now and still has no analysis, because a headword says nothing about
    // part of speech.
    expectAnalyses("walk", listed.analyzeWord("walk"), {});
  }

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

  // generate() refuses the same slots paradigm() omits. "beautifuler" and
  // "walkest" are not forms this build can stand behind: -er/-est need syllable
  // and stress data, and a lemma the table does not compare has neither.
  expectFeatureUnavailable("beautiful/ADJ/Cmp", [&] { engine.generate("beautiful", MorphPos::Adjective, MorphSlot::Cmp); });
  expectFeatureUnavailable("beautiful/ADJ/Sup", [&] { engine.generate("beautiful", MorphPos::Adjective, MorphSlot::Sup); });
  expectFeatureUnavailable("walk/ADJ/Cmp", [&] { engine.generate("walk", MorphPos::Adjective, MorphSlot::Cmp); });
  expectFeatureUnavailable("walk/ADJ/Sup", [&] { engine.generate("walk", MorphPos::Adjective, MorphSlot::Sup); });
  // A lemma the table does compare keeps answering: irregular comparison is
  // stored data, not a rule.
  expectForms("good/Cmp", engine.generate("good", MorphPos::Adjective, MorphSlot::Cmp), {"better"});
  expectForms("far/Sup", engine.generate("far", MorphPos::Adjective, MorphSlot::Sup),
              {"farthest", "furthest"});
  // The refusal is about the adjective slots only: the same lemma still inflects
  // as a noun and a verb.
  expectForms("beautiful/NOUN/Plural", engine.generate("beautiful", MorphPos::Noun, MorphSlot::Plural),
              {"beautifuls"});

  // The two entry points must agree slot by slot; that is the property a caller
  // relies on when it switches between them. Checking "go"/Past alone let the
  // other POS and slots drift, so this walks every pos and every slot it fills:
  // the forms a paradigm lists for a slot must be exactly what generate() answers
  // for the same slot, including the multi-form ones ("be"/Past) and the syncretic
  // ones ("cut" is Past and PastPart at once).
  for (const std::string_view lemma : {"go", "cut", "be", "walk", "good", "far", "mouse", "sheep", "read",
                                      "leaf", "make", "use"}) {
    expectParadigmMatchesGenerate(engine, lemma);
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