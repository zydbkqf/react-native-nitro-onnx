// §5.3: dictionary loading and the irregular -> dictionary -> suffix chain.
// Pure word-level logic, no tokenizer, no POS.

#include <cstdio>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "base/lemma_key.hpp"
#include "base/utf8_offset.hpp"
#include "lemma/LemmaEngine.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

std::string readFixture() {
  std::ifstream file(NITRO_ONNX_TEXT_FIXTURE_DIR "/lemma/en.bin");
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

const LemmaToken* find(const std::vector<LemmaToken>& tokens, const std::string& text) {
  for (const auto& token : tokens) {
    if (token.text == text) return &token;
  }
  return nullptr;
}

void expectLemma(const std::vector<LemmaToken>& tokens, const std::string& text,
                 const std::string& lemma, LemmaSource source) {
  const LemmaToken* token = find(tokens, text);
  if (token == nullptr) {
    std::fprintf(stderr, "FAIL missing token %s\n", text.c_str());
    ++g_failures;
    return;
  }
  if (token->lemma != lemma || token->source != source) {
    std::fprintf(stderr, "FAIL %s -> %s (%d), expected %s (%d)\n", text.c_str(),
                 token->lemma.c_str(), static_cast<int>(token->source), lemma.c_str(),
                 static_cast<int>(source));
    ++g_failures;
  }
}

void testDictionaryParsing() {
  LemmaDictionary dictionary;
  check(dictionary.load(readFixture()) == LemmaDictionaryStatus::Ok, "fixture parses");

  check(dictionary.load("cat\tcat\ncat\tcats\n") == LemmaDictionaryStatus::DuplicateEntry,
        "a duplicate word is rejected");
  check(dictionary.load("cat cat\n") == LemmaDictionaryStatus::InvalidLine,
        "a line without a tab is rejected");
  check(dictionary.load("cat\t\n") == LemmaDictionaryStatus::InvalidLine,
        "an empty lemma is rejected");
  check(dictionary.load(std::string("\xff\tbroken\n")) == LemmaDictionaryStatus::InvalidUtf8,
        "invalid UTF-8 is rejected");

  LemmaDictionary comments;
  check(comments.load("# comment\r\n\r\ncat\tcats\r\n") == LemmaDictionaryStatus::Ok,
        "comments, blank lines and CRLF are accepted");
  const std::string* entry = comments.lookup("cat");
  check(entry != nullptr && *entry == "cats", "tab separates word and lemma");

  check(comments.lookup("dog") == nullptr, "an unknown word has no entry");
  check(comments.lookup("CAT") != nullptr, "the lookup is case-insensitive");
}

void testChain() {
  LemmaDictionary dictionary;
  check(dictionary.load(readFixture()) == LemmaDictionaryStatus::Ok, "fixture parses");

  const std::string text =
      "The children went running, studies hoped making boxes bigger fastest cats unknown;";
  const LemmaResult result = lemmatize(dictionary, text);
  check(result.status == LemmaStatus::Ok, "lemmatisation succeeds");

  expectLemma(result.tokens, "children", "child", LemmaSource::Dict);
  expectLemma(result.tokens, "went", "go", LemmaSource::Dict);
  expectLemma(result.tokens, "running", "run", LemmaSource::Rule);
  expectLemma(result.tokens, "studies", "study", LemmaSource::Rule);
  expectLemma(result.tokens, "hoped", "hope", LemmaSource::Rule);
  expectLemma(result.tokens, "making", "make", LemmaSource::Rule);
  expectLemma(result.tokens, "boxes", "box", LemmaSource::Rule);
  expectLemma(result.tokens, "cats", "cat", LemmaSource::Rule);
  expectLemma(result.tokens, "bigger", "big", LemmaSource::Rule);
  expectLemma(result.tokens, "fastest", "fast", LemmaSource::Rule);
  expectLemma(result.tokens, "unknown", "unknown", LemmaSource::Identity);
  expectLemma(result.tokens, "The", "The", LemmaSource::Identity);

  // Spelling and punctuation never produce tokens.
  check(find(result.tokens, ",") == nullptr, "punctuation is not a token");
  check(find(result.tokens, ";") == nullptr, "trailing punctuation is not a token");

  for (const LemmaToken& token : result.tokens) {
    check(utf8SliceUtf16(text, token.start, token.end) == token.text,
          "start/end slice the original text");
  }
}

void testRules() {
  LemmaDictionary dictionary;
  check(dictionary.load(readFixture()) == LemmaDictionaryStatus::Ok, "fixture parses");

  const auto lems = [&](const std::string& word) { return lemmatize(dictionary, word); };

  // -ies only after a consonant; -es only after sibilants or `-oes`.
  expectLemma(lems("studies").tokens, "studies", "study", LemmaSource::Rule);
  // `ties` is not `-ies` on a consonant stem, so the plain `-s` rule wins.
  expectLemma(lems("ties").tokens, "ties", "tie", LemmaSource::Rule);
  expectLemma(lems("goes").tokens, "goes", "go", LemmaSource::Rule);
  expectLemma(lems("boxes").tokens, "boxes", "box", LemmaSource::Rule);

  // -ss / -us / -is are not plurals.
  expectLemma(lems("class").tokens, "class", "class", LemmaSource::Identity);
  expectLemma(lems("bus").tokens, "bus", "bus", LemmaSource::Identity);
  expectLemma(lems("this").tokens, "this", "this", LemmaSource::Identity);

  // -ied, doubled consonants, silent-e restoration.
  expectLemma(lems("studied").tokens, "studied", "study", LemmaSource::Rule);
  expectLemma(lems("stopped").tokens, "stopped", "stop", LemmaSource::Rule);
  expectLemma(lems("using").tokens, "using", "use", LemmaSource::Rule);

  // -er/-est need dictionary confirmation; `runn` is not a lemma, `run` is.
  expectLemma(lems("runner").tokens, "runner", "run", LemmaSource::Rule);
  expectLemma(lems("faster").tokens, "faster", "fast", LemmaSource::Rule);

  // Dictionary beats rules.
  expectLemma(lems("went").tokens, "went", "go", LemmaSource::Dict);
}

void testBoundaries() {
  LemmaDictionary dictionary;
  check(dictionary.load(readFixture()) == LemmaDictionaryStatus::Ok, "fixture parses");

  check(lemmatize(dictionary, "").tokens.empty(), "an empty string yields no tokens");
  check(lemmatize(dictionary, "   ").tokens.empty(), "whitespace yields no tokens");
  check(lemmatize(dictionary, "...").tokens.empty(), "punctuation yields no tokens");

  const LemmaResult broken = lemmatize(dictionary, std::string("a\xff b"));
  check(broken.status == LemmaStatus::InvalidUtf8, "invalid UTF-8 is reported");

  // Emoji and CJK are not word tokens, but they must not shift offsets.
  const std::string mixed = "😀 cats 中文";
  const LemmaResult result = lemmatize(dictionary, mixed);
  check(result.status == LemmaStatus::Ok, "a mixed script text still parses");
  const LemmaToken* cats = find(result.tokens, "cats");
  check(cats != nullptr, "the ASCII word survives emoji");
  check(cats != nullptr && utf8SliceUtf16(mixed, cats->start, cats->end) == "cats",
        "offsets count UTF-16 units, not bytes");
  const LemmaToken* cjk = find(result.tokens, "中文");
  check(cjk != nullptr && cjk->source == LemmaSource::Identity,
        "CJK stays an identity token, never a suffix rule");

  const std::string upper = "RUNNING Running running";
  const LemmaResult upperResult = lemmatize(dictionary, upper);
  for (const auto& token : upperResult.tokens) {
    check(token.lemma == "run", "case does not change the rule result");
  }
}

}  // namespace

// The dictionary is keyed by the lookup key from base/lemma_key.hpp, not by the
// literal spelling: without this, `Straße` and `STRAẞE` would be different
// entries and `ёлка`/`елка` handling could not be reasoned about at all.
void testDictionaryKeys() {
  LemmaDictionary german;
  // Straße / STRAẞE / ß: U+0053 U+0074 U+0072 U+0061 U+00DF U+0065
  check(german.load("Stra\xC3\x9F" "e\tstreet\n") == LemmaDictionaryStatus::Ok, "a non-ASCII key loads");
  check(german.lookup("stra\xC3\x9F" "e") != nullptr, "the lowercase spelling hits the entry");
  check(german.lookup("STRA\xE1\xBA\x9E" "E") != nullptr, "capital sharp s lowercases to \xC3\x9F");
  check(german.lookup("STRASSE") == nullptr, "simple mapping never expands sharp s to ss");

  LemmaDictionary accent;
  // E + U+0301 (decomposed) on the dictionary side, precomposed on the query side.
  check(accent.load("E\xCC\x81" "cole\tschool\n") == LemmaDictionaryStatus::Ok,
        "a decomposed key loads");
  check(accent.lookup("\xC3\x89" "COLE") != nullptr, "NFC runs before lowercase on the query");
  check(accent.lookup("\xC3\xA9" "cole") != nullptr, "both spellings land on one key");

  LemmaDictionary turkish;
  // U+0130 LATIN CAPITAL LETTER I WITH DOT ABOVE
  check(turkish.load("\xC4\xB0" "stanbul\tcity\n") == LemmaDictionaryStatus::Ok, "dotted capital i loads");
  check(turkish.lookup("istanbul") != nullptr, "dotted capital i lowercases to plain i, no combining dot");
  check(turkish.lookup("\xC4\xB1" "stanbul") == nullptr, "dotless i stays a different key");

  // Two spellings that collapse to one key must be a duplicate: the map would
  // otherwise keep whichever line came last and lose the other silently.
  LemmaDictionary collide;
  check(collide.load("cat\tcat\nCAT\tcats\n") == LemmaDictionaryStatus::DuplicateEntry,
        "keys that only differ by case are duplicates");
  check(collide.load("\xC4\xB0" "\tfirst\ni\tsecond\n") == LemmaDictionaryStatus::DuplicateEntry,
        "keys that only differ by Unicode lowercase are duplicates");

  // The stored lemma keeps the dictionary's spelling; the caller's normalized
  // input is only a key.
  LemmaDictionary spelling;
  check(spelling.load("\xC3\x89" "COLE\tschool\n") == LemmaDictionaryStatus::Ok, "mixed-case entry loads");
  const std::string* lemma = spelling.lookup("\xC3\xA9" "cole");
  check(lemma != nullptr && *lemma == "school", "lookup returns the stored lemma, not the query");
}

// indexInfo() answers "can two devices' lemmas be compared at all" (P2-gaps
// §9.4). It must be stable for one dictionary, change when the dictionary
// changes, and never claim the order it did not use.
void testIndexInfo() {
  LemmaDictionary dictionary;
  check(dictionary.load(readFixture()) == LemmaDictionaryStatus::Ok, "fixture parses");
  const std::optional<LemmaIndexInfo> described = describeLemmaIndex(dictionary);
  check(described.has_value(), "a loaded dictionary is describable");
  if (!described.has_value()) return;
  const LemmaIndexInfo info = *described;

  check(info.normalizationOrder == "nfc-then-lower", "normalization order is stated");
  check(info.unicodeVersion == "18.0.0", "unicode version is reported");
  check(info.lowercaseMappingDigest == std::string(kLowercaseMappingDigest), "mapping digest is the table's");
  check(info.lowercaseMappingDigest.size() == 64, "mapping digest is a full sha256");
  check(info.dictionaryDigest.size() == 64, "dictionary digest is a full sha256");
  check(info.indexRevision.size() == 16, "revision is shortened for log lines");
  // The dictionary *is* the word list, so the flag is part of the identity rather
  // than a property someone could forget to set.
  check(info.headwordList, "the lemmatizer's identity always carries a word list");

  // Same bytes, a second object: nothing about the identity may move.
  LemmaDictionary again;
  check(again.load(readFixture()) == LemmaDictionaryStatus::Ok, "fixture parses twice");
  check(describeLemmaIndex(again)->indexRevision == info.indexRevision, "revision is stable across loads");

  // One changed lemma is a different table, whatever the entries still answer.
  LemmaDictionary changed;
  check(changed.load("city\tcities\n") == LemmaDictionaryStatus::Ok, "alternate dictionary loads");
  check(changed.digest() != dictionary.digest(), "a different file has a different digest");
  check(describeLemmaIndex(changed)->indexRevision != info.indexRevision, "revision follows the dictionary");

  // Reordering lines keeps lookups identical but changes the artifact; the
  // revision says so rather than pretending the two files are one.
  LemmaDictionary reordered;
  check(reordered.load("city\tcities\nrun\trun\n") == LemmaDictionaryStatus::Ok, "reordered loads");
  LemmaDictionary ordered;
  check(ordered.load("run\trun\ncity\tcities\n") == LemmaDictionaryStatus::Ok, "original order loads");
  check(describeLemmaIndex(reordered)->indexRevision != describeLemmaIndex(ordered)->indexRevision,
        "line order changes the revision");

  // Before a load there is nothing to describe, and an empty digest must not
  // read as "the empty dictionary".
  LemmaDictionary fresh;
  check(!fresh.loaded(), "a new dictionary is not loaded");
  check(fresh.digest().empty(), "an unloaded dictionary has no digest");
  check(!describeLemmaIndex(fresh).has_value(), "an unloaded dictionary has no identity");

  // An empty file is a loaded dictionary with no entries, which is a different
  // state from never loaded: it has a real digest (the empty string's) and a
  // real revision.
  LemmaDictionary emptyFile;
  check(emptyFile.load("") == LemmaDictionaryStatus::Ok, "an empty file loads");
  check(emptyFile.loaded() && emptyFile.empty(), "an empty file is loaded and empty");
  check(emptyFile.digest() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "the empty digest is sha256 of no bytes");
  check(describeLemmaIndex(emptyFile).has_value(), "an empty file still has an identity");
}

// A rejected file must not leave a half-built dictionary behind: entries without
// a digest can be queried but cannot be identified, and a component that swallows
// the load error would then answer from the fragment.
void testFailedLoadIsTransactional() {
  LemmaDictionary dictionary;
  check(dictionary.load("cat\tcat\n") == LemmaDictionaryStatus::Ok, "baseline loads");
  const std::string before = dictionary.digest();
  const std::string beforeRevision = describeLemmaIndex(dictionary)->indexRevision;

  // `cat` is accepted, then the line without a tab rejects the whole file.
  check(dictionary.load("cat\tcat\nbroken\n") == LemmaDictionaryStatus::InvalidLine, "a bad line is rejected");
  check(dictionary.digest() == before, "a failed load keeps the previous digest");
  const std::string* cat = dictionary.lookup("cat");
  check(cat != nullptr && *cat == "cat", "a failed load keeps the previous entries");
  check(dictionary.lookup("broken") == nullptr, "the half-parsed entry never becomes visible");
  check(describeLemmaIndex(dictionary)->indexRevision == beforeRevision, "identity is unchanged");

  check(dictionary.load("cat\tcats\nCAT\tcats\n") == LemmaDictionaryStatus::DuplicateEntry, "a duplicate is rejected");
  check(dictionary.digest() == before, "a duplicate keeps the previous digest");
  check(dictionary.load(std::string("\xff\tx\n")) == LemmaDictionaryStatus::InvalidUtf8, "invalid utf-8 is rejected");
  check(dictionary.digest() == before, "invalid utf-8 keeps the previous digest");

  // A fresh object that only ever saw a rejected file stays unloaded and empty.
  LemmaDictionary untouched;
  check(untouched.load("broken\n") == LemmaDictionaryStatus::InvalidLine, "a fresh object rejects");
  check(!untouched.loaded(), "a failed first load leaves it unloaded");
  check(untouched.digest().empty(), "a failed first load leaves no digest");
  check(!describeLemmaIndex(untouched).has_value(), "a failed first load has no identity");
  check(untouched.lookup("broken") == nullptr, "a failed first load has no entries");
}

// The key buffer is caller-owned and reused, so it must behave as if fresh every
// time: no stale suffix from a longer query, no leftover key from a failed one.
void testScratchLookup() {
  LemmaDictionary dictionary;
  check(dictionary.load("cat\tcat\nstraße\tStraße\n") == LemmaDictionaryStatus::Ok, "scratch fixture loads");

  std::string scratch;
  const std::string* wildcard = dictionary.lookup("CAT", scratch);
  check(wildcard != nullptr && *wildcard == "cat", "a longer query hits through the scratch");
  const std::string* shorter = dictionary.lookup("cat", scratch);
  check(shorter != nullptr && *shorter == "cat", "a shorter query after a longer one still hits");
  check(dictionary.lookup("ca", scratch) == nullptr, "no stale suffix turns 'ca' into a hit");

  // Non-ASCII leaves a different kind of key in the buffer (utf8proc_map path),
  // and an ASCII query right after it must not inherit any of it.
  const std::string* nonAscii = dictionary.lookup("STRAẞE", scratch);
  check(nonAscii != nullptr && *nonAscii == "Straße", "a non-ascii query normalizes through the scratch");
  check(dictionary.lookup("cat", scratch) != nullptr, "an ascii query after a non-ascii one still hits");

  check(dictionary.lookup(std::string("\xff"), scratch) == nullptr, "invalid utf-8 misses");
  check(dictionary.lookup("cat", scratch) != nullptr, "a failed query leaves nothing behind");

  // Same answers as the allocating overload: the scratch variant is a cost
  // change, not a behavior change.
  for (const char* word : {"cat", "Cat", "CAT", "straße", "Straße", "STRAẞE", "dog", ""}) {
    const std::string* one = dictionary.lookup(word);
    const std::string* two = dictionary.lookup(word, scratch);
    check((one == nullptr) == (two == nullptr), (std::string("same hit for ") + word).c_str());
    if (one != nullptr && two != nullptr) check(*one == *two, (std::string("same lemma for ") + word).c_str());
  }
}

int main() {
  testDictionaryParsing();
  testChain();
  testRules();
  testBoundaries();
  testDictionaryKeys();
  testIndexInfo();
  testFailedLoadIsTransactional();
  testScratchLookup();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("lemma_engine_test ok\n");
  return 0;
}
