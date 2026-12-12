// Checks on the dictionary pair that actually ships (dict-spell-en), not on a
// fixture: the fixture proves the adapter works, this proves en_US.aff / en_US.dic
// parse with the vendored Hunspell and produce the answers the README quotes.
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/spell_bundled_test

#include <cstdio>
#include <string>

#include "TextErrors.hpp"
#include "hunspell/hunspell_adapter.hpp"

using namespace nitro::onnx::text;

#ifndef NITRO_ONNX_TEXT_SPELL_REAL_DIR
#define NITRO_ONNX_TEXT_SPELL_REAL_DIR ""
#endif

namespace {

int g_failures = 0;

void expectTrue(bool actual, const char* what, int line) {
  if (!actual) {
    std::printf("  FAIL %s (line %d)\n", what, line);
    ++g_failures;
  }
}

#define EXPECT_TRUE(a) expectTrue((a), #a, __LINE__)

bool suggests(const HunspellAdapter& adapter, const char* word, const char* candidate, size_t cap) {
  for (const auto& hit : adapter.suggest(word, cap)) {
    if (hit.word == candidate) return true;
  }
  return false;
}

}  // namespace

int main() {
  const std::string dir = NITRO_ONNX_TEXT_SPELL_REAL_DIR;
  const auto adapter = HunspellAdapter::create(dir + "/en_US.aff", dir + "/en_US.dic");

  // A word the dictionary has, and one it must not accept.
  EXPECT_TRUE(adapter->check("the"));
  EXPECT_TRUE(adapter->check("learning"));
  EXPECT_TRUE(!adapter->check("teh"));
  EXPECT_TRUE(!adapter->check("recieve"));

  // Affix rules are what make en_US worth its 540 KB: `learning` comes from a
  // stem plus `-ing`, and the pair has to expose that through check().
  EXPECT_TRUE(adapter->check("learned"));
  EXPECT_TRUE(adapter->check("studies"));

  // Transposed/omitted letters: `receive` and `address` come first.
  EXPECT_TRUE(suggests(*adapter, "recieve", "receive", 5));
  EXPECT_TRUE(suggests(*adapter, "adress", "address", 5));

  // `teh` is the honest caveat: Hunspell ranks phonetic neighbours first, so the
  // right word is 9th of 20 and is *not* in the default 5. Pinned here so the
  // README's advice ("ask for more than 5, or do not show the raw list") is a
  // tested statement about this dictionary rather than a guess.
  EXPECT_TRUE(!suggests(*adapter, "teh", "the", 5));
  EXPECT_TRUE(suggests(*adapter, "teh", "the", 20));

  // A word that is spelled correctly must not come back as its own suggestion.
  EXPECT_TRUE(!suggests(*adapter, "the", "the", 5));

  if (g_failures != 0) {
    std::fprintf(stderr, "spell_bundled_test: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("spell_bundled_test: all checks passed\n");
  return 0;
}