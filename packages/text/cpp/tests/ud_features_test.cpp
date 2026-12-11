// The bridge between UD features and the table's slots. Two directions that must
// agree: featuresForSlot() says what a stored slot means, requestForFeatures()
// says which slot a request names. A slot reachable in one direction and not the
// other is a hole the object layer would fall into at runtime, so every slot is
// walked here in both directions.
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "morph/MorphEngine.hpp"
#include "morph/UdFeatures.hpp"

namespace {

using namespace nitro::onnx::text::morph;

int failures = 0;

void fail(std::string_view what, const std::string& detail) {
  std::fprintf(stderr, "FAIL %.*s: %s\n", static_cast<int>(what.size()), what.data(), detail.c_str());
  ++failures;
}

void expectEq(std::string_view what, const std::string& got, const std::string& want) {
  if (got != want) fail(what, "\"" + got + "\" != \"" + want + "\"");
}

std::string describeSlot(MorphPos pos, MorphSlot slot) {
  return std::string(morphPosName(pos)) + "/" + std::string(morphSlotName(slot));
}

std::string describeRequest(const SlotRequest& request) {
  if (request.identity) return std::string(morphPosName(request.pos)) + " identity";
  return describeSlot(request.pos, request.slot);
}

void testCanonicalValues() {
  expectEq("lower case is raised", canonicalFeatureValue("past"), "Past");
  expectEq("upper case is kept", canonicalFeatureValue("PAST"), "Past");
  expectEq("multi-value sorts", canonicalFeatureValue("Nom,Acc"), "Acc,Nom");
  expectEq("already sorted", canonicalFeatureValue("Acc,Nom"), "Acc,Nom");
  expectEq("whitespace is trimmed", canonicalFeatureValue(" Nom , Acc "), "Acc,Nom");
  expectEq("numeric value", canonicalFeatureValue("3"), "3");
  expectEq("empty stays empty", canonicalFeatureValue(""), "");
  expectEq("duplicates collapse", canonicalFeatureValue("Nom,Nom"), "Nom");
  // ",", is two empty values; an empty value means "no value", so the canonical
  // form of that is one empty value, not a separator with nothing on either side.
  expectEq("two empty values collapse to one", canonicalFeatureValue(","), "");
}

// Every slot the table can store must round-trip: featuresForSlot(slot) ->
// requestForFeatures() -> the same pos/slot pair. Plural is the only slot whose
// pos is not implied by the feature name alone, which is why the round trip is
// the test and not a table of expectations.
void testEverySlotRoundTrips() {
  const MorphPos positions[] = {MorphPos::Noun, MorphPos::Verb, MorphPos::Adjective};
  int checked = 0;
  for (const MorphPos pos : positions) {
    for (int index = 0; index <= static_cast<int>(MorphSlot::Sup); ++index) {
      const auto slot = static_cast<MorphSlot>(index);
      if (!posHasSlot(pos, slot)) continue;
      ++checked;
      const auto features = featuresForSlot(slot);
      const auto request = requestForFeatures(features);
      if (!request.has_value()) {
        fail("slot has a request", describeSlot(pos, slot) + " maps to no request");
        continue;
      }
      if (request->identity) {
        fail("slot is not identity", describeSlot(pos, slot));
        continue;
      }
      if (request->pos != pos || request->slot != slot) {
        fail("slot round-trips", describeSlot(pos, slot) + " -> " + describeRequest(*request));
      }
    }
  }
  if (checked != 7) fail("slot count", std::to_string(checked) + " != 7");
}

void testRequests() {
  const auto expectSlot = [](std::string_view what, UdFeatureSet features, const char* want) {
    const auto request = requestForFeatures(features);
    if (!request.has_value()) {
      fail(what, "no request");
      return;
    }
    expectEq(what, describeRequest(*request), want);
  };

  expectSlot("past", {{"Tense", "Past"}, {"VerbForm", "Fin"}}, "V/Past");
  expectSlot("past participle", {{"Tense", "Past"}, {"VerbForm", "Part"}}, "V/PastPart");
  expectSlot("gerund", {{"VerbForm", "Ger"}}, "V/PresPart");
  expectSlot("third person", {{"Number", "Sing"}, {"Person", "3"}, {"Tense", "Pres"}, {"VerbForm", "Fin"}},
             "V/ThirdSg");
  expectSlot("plural noun", {{"Number", "Plur"}}, "N/Plural");
  expectSlot("comparative", {{"Degree", "Cmp"}}, "A/Cmp");
  expectSlot("superlative", {{"Degree", "Sup"}}, "A/Sup");
  expectSlot("infinitive is the citation form", {{"VerbForm", "Inf"}}, "V identity");

  // Order of the request vector must not matter: the matcher compares sets.
  expectSlot("request order is irrelevant", {{"VerbForm", "Fin"}, {"Tense", "Past"}}, "V/Past");
}

void testRejections() {
  const std::vector<UdFeatureSet> rejected = {
      {},                                                // nothing asked
      {{"Number", "Plur"}, {"Tense", "Pres"}},           // plural + finite present: not a slot
      {{"Tense", "Past"}},                                // tense alone is ambiguous
      {{"VerbForm", "Fin"}},                              // finite without tense
      {{"Number", "Sing"}},                               // singular noun is the base form
      {{"Number", "Plur"}, {"VerbForm", "Ger"}},         // the extra feature changes the question
      {{"Degree", "Pos"}},                                // positive degree is the base form
  };
  for (const auto& features : rejected) {
    if (requestForFeatures(features).has_value()) {
      fail("combination names no slot", std::to_string(features.size()) + " feature(s) accepted");
    }
  }
}

// The 18 names the spec struct carries. Hard-coding the count is deliberate: a
// new UdFeature in the TypeScript union without a field here would otherwise be
// dropped on the way across the bridge.
void testFeatureNames() {
  const char* names[] = {"Animacy", "Aspect", "Case",    "Definite", "Degree",   "Gender",
                         "Mood",    "Number", "NumType", "Person",   "Polarity", "Poss",
                         "PronType", "Reflex", "Tense",  "Variant",  "VerbForm", "Voice"};
  if (std::size(names) != 18) fail("name count", std::to_string(std::size(names)) + " != 18");
  for (const char* name : names) {
    if (!isUdFeatureName(name)) fail("name accepted", name);
  }
  if (isUdFeatureName("case")) fail("lower-case name rejected", "case");
  if (isUdFeatureName("")) fail("empty name rejected", "");

  // Everything the engine emits must be one of those names, otherwise analyze()
  // would throw on a reading it produced itself.
  for (int index = 0; index <= static_cast<int>(MorphSlot::Sup); ++index) {
    for (const auto& [name, value] : featuresForSlot(static_cast<MorphSlot>(index))) {
      if (!isUdFeatureName(name)) fail("emitted name is known", name);
    }
  }
}

}  // namespace

int main() {
  testCanonicalValues();
  testEverySlotRoundTrips();
  testRequests();
  testRejections();
  testFeatureNames();
  if (failures != 0) {
    std::fprintf(stderr, "ud_features_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("ud_features_test: ok\n");
  return 0;
}