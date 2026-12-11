// Checks cpp/morph/EnMorphRules.cpp against the JS reference implementation.
//
// The fixture is generated from scripts/lib/en-morph-rules.mjs, so the JS side
// owns the rules and this test only proves the mirror agrees. That direction is
// deliberate: the table generator and the paradigm checks in CI all consume the
// JS rules, so if the two disagree the JS answer is the one already recorded in
// committed data.
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "assets/json.hpp"
#include "morph/EnMorphRules.hpp"

namespace {

using nitro::onnx::text::assets::JsonValue;
using namespace nitro::onnx::text::morph;

int failures = 0;

void expectEq(std::string_view what, const std::string& actual, const std::string& expected) {
  if (actual == expected) return;
  std::fprintf(stderr, "FAIL %.*s: got \"%s\", want \"%s\"\n", static_cast<int>(what.size()), what.data(),
               actual.c_str(), expected.c_str());
  ++failures;
}

void expectTrue(std::string_view what, bool value) {
  if (value) return;
  std::fprintf(stderr, "FAIL %.*s\n", static_cast<int>(what.size()), what.data());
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

std::string runRule(const std::string& fn, std::string_view lemma) {
  if (fn == "pluralize") return pluralize(lemma);
  if (fn == "thirdPerson") return thirdPerson(lemma);
  if (fn == "pastTense") return pastTense(lemma);
  if (fn == "presentParticiple") return presentParticiple(lemma);
  if (fn == "comparative") return comparative(lemma);
  if (fn == "superlative") return superlative(lemma);
  std::fprintf(stderr, "unknown rule \"%s\" in the fixture\n", fn.c_str());
  std::exit(2);
}

}  // namespace

int main() {
  const std::string source = readFile(NITRO_ONNX_TEXT_FIXTURE_DIR "/morph-golden-en.json");
  const JsonValue document = nitro::onnx::text::assets::parseJson(source, "morph-golden-en.json");
  const JsonValue* cases = document.find("cases");
  expectTrue("fixture has cases", cases != nullptr && cases->isArray());
  if (cases == nullptr || !cases->isArray()) return 1;

  std::size_t checked = 0;
  for (const JsonValue& item : cases->items()) {
    const JsonValue* lemmaValue = item.find("lemma");
    const JsonValue* fnValue = item.find("fn");
    const JsonValue* expectedValue = item.find("expected");
    expectTrue("case has lemma/fn/expected",
               lemmaValue != nullptr && fnValue != nullptr && expectedValue != nullptr);
    if (lemmaValue == nullptr || fnValue == nullptr || expectedValue == nullptr) continue;
    const std::string label = fnValue->string() + "(" + lemmaValue->string() + ")";
    expectEq(label, runRule(fnValue->string(), lemmaValue->string()), expectedValue->string());
    ++checked;
  }
  expectTrue("fixture is not empty", checked >= 50);

  // Behaviour the fixture cannot express because it is about rejecting input.
  expectTrue("rejects empty", !isRegularAlphabet(""));
  expectTrue("rejects digits", !isRegularAlphabet("run2"));
  expectTrue("rejects uppercase", !isRegularAlphabet("Run"));
  expectTrue("rejects leading hyphen", !isRegularAlphabet("-run"));
  expectTrue("rejects trailing hyphen", !isRegularAlphabet("run-"));
  expectTrue("accepts hyphenated", isRegularAlphabet("well-known"));
  expectTrue("accepts plain word", isRegularAlphabet("run"));

  // The doubling decision is the one rule callers ask about directly.
  expectTrue("run doubles", doublesFinal("run"));
  expectTrue("stop doubles", doublesFinal("stop"));
  expectTrue("visit does not double", !doublesFinal("visit"));
  expectTrue("play does not double (y)", !doublesFinal("play"));
  expectTrue("snow does not double (w)", !doublesFinal("snow"));
  expectTrue("fix does not double (x)", !doublesFinal("fix"));
  expectTrue("open does not double (two vowels)", !doublesFinal("open"));

  if (failures != 0) {
    std::fprintf(stderr, "morph_rules_test: %d failure(s)\n", failures);
    return 1;
  }
  std::printf("morph_rules_test: %zu golden case(s) OK\n", checked);
  return 0;
}