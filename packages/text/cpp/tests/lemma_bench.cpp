// Timing harness for the lemma lookup path (P2-gaps §9.4).
//
// Not registered with ctest: it asserts nothing and its numbers mean nothing on a
// loaded machine. Build it with -DNITRO_ONNX_TEXT_BUILD_TESTS=ON and a Release
// config, run it twice (the first pass warms the dictionary), and compare the
// second pass before and after a change on the same machine.
//
//   cmake --build . --target lemma_bench && ./lemma_bench
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "base/lemma_key.hpp"
#include "lemma/LemmaEngine.hpp"

using namespace nitro::onnx::text;
using Clock = std::chrono::steady_clock;

namespace {

double msSince(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

std::string readFixture() {
  std::ifstream file(NITRO_ONNX_TEXT_FIXTURE_DIR "/lemma/en.bin");
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

}  // namespace

int main() {
  LemmaDictionary dictionary;
  if (dictionary.load(readFixture()) != LemmaDictionaryStatus::Ok) {
    std::fprintf(stderr, "fixture failed to load\n");
    return 1;
  }

  // ASCII words that miss the dictionary: the worst case for the key path,
  // nothing short-circuits before normalization.
  std::vector<std::string> words = {"running", "studies", "bigger", "quickly", "zebras",
                                    "unmistakable", "preprocessing", "reconsidered"};
  constexpr int kLookups = 200000;
  const bool sink = [&] {
    bool any = false;
    for (int i = 0; i < kLookups; ++i) any = any || dictionary.lookup(words[i % words.size()]) == nullptr;
    return any;
  }();
  const auto lookupStart = Clock::now();
  std::size_t hits = 0;
  for (int i = 0; i < kLookups; ++i) {
    if (dictionary.lookup(words[i % words.size()]) != nullptr) ++hits;
  }
  const double lookupMs = msSince(lookupStart);
  std::printf("lookup      %8.2f ms  %6.1f ns/word  (%zu hits, %d warmup)\n", lookupMs,
              lookupMs * 1e6 / kLookups, hits, static_cast<int>(sink));

  const std::string paragraph =
      "The studies were running quickly while bigger zebras reconsidered unmistakable "
      "preprocessing, and the cats sat on mats studying nouns. ";
  std::string text;
  while (text.size() < 400000) text += paragraph;

  const auto lemmatizeStart = Clock::now();
  const LemmaResult result = lemmatize(dictionary, text);
  const double lemmatizeMs = msSince(lemmatizeStart);
  std::printf("lemmatize   %8.2f ms  %6.1f ns/token (%zu tokens, %zu bytes)\n", lemmatizeMs,
              lemmatizeMs * 1e6 / static_cast<double>(result.tokens.size()), result.tokens.size(),
              text.size());

  // Non-ASCII goes through utf8proc_map regardless, so it shows what the fast
  // path does not buy.
  std::vector<std::string> accented = {"Straße", "Éclair", "İstanbul", "Ωmega", "naïve", "über"};
  const auto nonAsciiStart = Clock::now();
  std::size_t nonAsciiHits = 0;
  for (int i = 0; i < kLookups / 4; ++i) {
    if (dictionary.lookup(accented[i % accented.size()]) != nullptr) ++nonAsciiHits;
  }
  const double nonAsciiMs = msSince(nonAsciiStart);
  std::printf("lookup(lat) %8.2f ms  %6.1f ns/word  (%zu hits)\n", nonAsciiMs,
              nonAsciiMs * 1e6 / (kLookups / 4), nonAsciiHits);
  return 0;
}
