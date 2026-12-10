#include <cstdio>
#include <string>
#include <vector>

#include "base/sentence_break.hpp"
#include "base/utf8_offset.hpp"
#include "grammar/GrammarRules.hpp"

namespace {

using nitro::onnx::text::applyGrammarRules;
using nitro::onnx::text::GrammarRuleSuggestion;
using nitro::onnx::text::splitSentences;
using nitro::onnx::text::utf8SliceUtf16;

int failures = 0;

void check(bool condition, const char* label) {
  if (!condition) {
    std::printf("FAIL %s\n", label);
    ++failures;
  }
}

std::string slice(const std::string& text, const GrammarRuleSuggestion& rule) {
  return utf8SliceUtf16(text, rule.start, rule.end);
}

std::vector<GrammarRuleSuggestion> run(const std::string& text) {
  return applyGrammarRules(text, splitSentences(text).spans);
}

bool hasRule(const std::vector<GrammarRuleSuggestion>& rules, const std::string& id,
             const std::string& expectedText, const std::string& text) {
  for (const auto& rule : rules) {
    if (rule.ruleId == id && slice(text, rule) == expectedText) return true;
  }
  return false;
}

void testArticles() {
  const std::string text = "This is a apple. An dog runs.";
  const auto rules = run(text);
  check(hasRule(rules, "a-an", "a", text), "a before vowel");
  check(hasRule(rules, "a-an", "An", text), "an before consonant");
}

void testRepeatedAndCase() {
  const std::string text = "the cat sat. The the dog.";
  const auto rules = run(text);
  check(hasRule(rules, "sentence-case", "t", text), "lowercase sentence start");
  check(hasRule(rules, "repeated-word", "the", text), "repeated word");
}

void testDoubleSpace() {
  const std::string text = "It  is good.";
  const auto rules = run(text);
  check(hasRule(rules, "double-space", " ", text), "double space span");
  check(rules.size() == 1, "no extra rules for double space");
}

void testItsAndSubjectVerb() {
  const std::string text = "Its running fast. He go home.";
  const auto rules = run(text);
  check(hasRule(rules, "its-it-is", "Its", text), "its before -ing");
  check(hasRule(rules, "subject-verb", "go", text), "he + base verb");
}

void testCjkIsQuiet() {
  const std::string text = "这是一个测试。";
  const auto rules = run(text);
  check(rules.empty(), "CJK text yields no rule suggestions");
}

void testSpansStayInsideSentences() {
  const std::string text = "a apple. He go.  Two spaces.";
  const auto split = splitSentences(text);
  const auto rules = run(text);
  for (const auto& rule : rules) {
    bool inside = false;
    for (const auto& span : split.spans) {
      if (rule.start >= span.start && rule.end <= span.end) inside = true;
    }
    check(inside, "rule span outside a sentence");
    check(rule.start >= 0 && rule.end > rule.start, "rule span must be non-empty");
  }
  for (size_t i = 1; i < rules.size(); ++i) {
    check(rules[i - 1].start <= rules[i].start, "rules sorted by start");
  }
}

}  // namespace

int main() {
  testArticles();
  testRepeatedAndCase();
  testDoubleSpace();
  testItsAndSubjectVerb();
  testCjkIsQuiet();
  testSpansStayInsideSentences();
  if (failures != 0) {
    std::printf("grammar_rules_test %d failure(s)\n", failures);
    return 1;
  }
  std::printf("grammar_rules_test ok\n");
  return 0;
}
