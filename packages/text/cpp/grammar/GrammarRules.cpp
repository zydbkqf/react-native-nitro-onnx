#include "GrammarRules.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <unordered_map>

#include "base/utf8_offset.hpp"
#include "base/word_splitter.hpp"

namespace nitro::onnx::text {
namespace {

struct OffsetToken {
  std::string text;
  int32_t start = -1;
  int32_t end = -1;
};

std::vector<OffsetToken> tokensOf(std::string_view sentence, int32_t base) {
  std::vector<OffsetToken> tokens;
  WordSplitResult split = splitWords(sentence);
  if (split.status != WordSplitStatus::Ok) return tokens;
  tokens.reserve(split.tokens.size());
  for (const WordToken& word : split.tokens) {
    tokens.push_back(OffsetToken{word.text, base + word.start, base + word.end});
  }
  return tokens;
}

std::string lowerAscii(std::string value) {
  for (char& c : value) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return value;
}

bool isAsciiLetter(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }

bool startsWithVowelLetter(const std::string& word) {
  if (word.empty()) return false;
  const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(word.front())));
  return c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u';
}

void add(std::vector<GrammarRuleSuggestion>& out, const char* rule, int32_t start, int32_t end,
         const std::string& message) {
  out.push_back(GrammarRuleSuggestion{rule, start, end, message});
}

void applyArticleRule(const std::vector<OffsetToken>& tokens,
                      std::vector<GrammarRuleSuggestion>& out) {
  for (size_t i = 0; i + 1 < tokens.size(); ++i) {
    const std::string lower = lowerAscii(tokens[i].text);
    if (lower != "a" && lower != "an") continue;
    const bool vowel = startsWithVowelLetter(tokens[i + 1].text);
    if (lower == "a" && vowel) {
      add(out, "a-an", tokens[i].start, tokens[i].end, "Use 'an' before a vowel sound");
    } else if (lower == "an" && !vowel) {
      add(out, "a-an", tokens[i].start, tokens[i].end, "Use 'a' before a consonant sound");
    }
  }
}

void applyRepeatedWordRule(const std::vector<OffsetToken>& tokens,
                           std::vector<GrammarRuleSuggestion>& out) {
  for (size_t i = 1; i < tokens.size(); ++i) {
    if (lowerAscii(tokens[i - 1].text) == lowerAscii(tokens[i].text)) {
      add(out, "repeated-word", tokens[i].start, tokens[i].end,
          "Repeated word '" + tokens[i].text + "'");
    }
  }
}

void applySentenceCaseRule(const std::vector<OffsetToken>& tokens,
                           std::vector<GrammarRuleSuggestion>& out) {
  if (tokens.empty()) return;
  const std::string& first = tokens.front().text;
  if (first.empty()) return;
  if (isAsciiLetter(first.front()) && first.front() >= 'a' && first.front() <= 'z') {
    add(out, "sentence-case", tokens.front().start, tokens.front().start + 1,
        "Sentence should start with a capital letter");
  }
}

void applyDoubleSpaceRule(std::string_view sentence, int32_t base,
                          std::vector<GrammarRuleSuggestion>& out) {
  int32_t offset = 0;
  size_t i = 0;
  while (i < sentence.size()) {
    const unsigned char lead = static_cast<unsigned char>(sentence[i]);
    const size_t length = lead < 0x80 ? 1 : (lead & 0xe0) == 0xc0 ? 2 : (lead & 0xf0) == 0xe0 ? 3 : 4;
    if (lead == ' ' && i + 1 < sentence.size() && sentence[i + 1] == ' ') {
      size_t run = 0;
      while (i + run < sentence.size() && sentence[i + run] == ' ') ++run;
      add(out, "double-space", base + offset + 1, base + offset + static_cast<int32_t>(run),
          "Multiple consecutive spaces");
      offset += static_cast<int32_t>(run);
      i += run;
      continue;
    }
    // UTF-16 code units: only 4-byte code points occupy two units; 2- and
    // 3-byte code points occupy one.
    offset += (length == 4) ? 2 : 1;
    i += length;
  }
}

void applyItsRule(const std::vector<OffsetToken>& tokens, std::vector<GrammarRuleSuggestion>& out) {
  for (size_t i = 0; i + 1 < tokens.size(); ++i) {
    if (lowerAscii(tokens[i].text) != "its") continue;
    const std::string next = lowerAscii(tokens[i + 1].text);
    const bool verbLooking = next.size() > 3 && (next.compare(next.size() - 3, 3, "ing") == 0 ||
                                                 next.compare(next.size() - 2, 2, "ed") == 0);
    if (verbLooking) {
      add(out, "its-it-is", tokens[i].start, tokens[i].end, "Use \"it's\" before a verb");
    }
  }
}

void applySubjectVerbRule(const std::vector<OffsetToken>& tokens,
                          std::vector<GrammarRuleSuggestion>& out) {
  static const std::map<std::string, std::string> kThirdPerson{
      {"go", "goes"},     {"do", "does"},     {"have", "has"},   {"make", "makes"},
      {"like", "likes"},   {"want", "wants"},   {"need", "needs"}, {"look", "looks"},
      {"seem", "seems"},   {"work", "works"},   {"live", "lives"}, {"play", "plays"}};
  static const std::unordered_map<std::string, bool> kSingularSubject{
      {"he", true}, {"she", true}, {"it", true}, {"this", true}, {"that", true}};
  for (size_t i = 0; i + 1 < tokens.size(); ++i) {
    if (kSingularSubject.count(lowerAscii(tokens[i].text)) == 0) continue;
    const std::string verb = lowerAscii(tokens[i + 1].text);
    const auto entry = kThirdPerson.find(verb);
    if (entry == kThirdPerson.end()) continue;
    add(out, "subject-verb", tokens[i + 1].start, tokens[i + 1].end,
        "Use '" + entry->second + "' with a third-person singular subject");
  }
}

}  // namespace

std::vector<GrammarRuleSuggestion> applyGrammarRules(std::string_view utf8,
                                                    const std::vector<SentenceSpan>& sentences) {
  std::vector<GrammarRuleSuggestion> out;
  const Utf16ByteIndex units(utf8);
  for (const SentenceSpan& span : sentences) {
    if (span.start < 0 || span.end <= span.start) continue;
    const std::string_view sentence = units.slice(span.start, span.end);
    const std::vector<OffsetToken> tokens = tokensOf(sentence, span.start);
    applyArticleRule(tokens, out);
    applyRepeatedWordRule(tokens, out);
    applySentenceCaseRule(tokens, out);
    applyDoubleSpaceRule(sentence, span.start, out);
    applyItsRule(tokens, out);
    applySubjectVerbRule(tokens, out);
  }
  std::stable_sort(out.begin(), out.end(), [](const GrammarRuleSuggestion& a,
                                              const GrammarRuleSuggestion& b) {
    if (a.start != b.start) return a.start < b.start;
    if (a.end != b.end) return a.end < b.end;
    return a.ruleId < b.ruleId;
  });
  return out;
}

}
