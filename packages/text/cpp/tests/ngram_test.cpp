// §5.9: NGM1 layout, ARPA backoff and the tokenizer/fingerprint contract.
// Pure logic: no ONNX session and no real language model file.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "ngram/NgramReader.hpp"
#include "ngram/NgramScoringEngine.hpp"
#include "ngram/NgramTokenizer.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

bool near(float a, float b) { return std::fabs(a - b) < 1e-4f; }

NgramModel makeModel() {
  NgramModel model;
  model.order = 3;
  model.tokenization = "word:en";
  model.unkId = 0;
  model.vocab = {"<unk>", "a", "b", "c"};
  model.vocabSize = 4;
  model.unigrams = {
      {0, -5.0f, 0.0f, false},
      {1, -1.0f, -0.3f, true},
      {2, -0.7f, -0.4f, true},
      {3, -1.2f, 0.0f, false},
  };
  model.unkLog10 = -5.0f;
  model.bigrams = {
      {1, 2, -0.5f, -0.2f, true},
      {2, 3, -0.6f, 0.0f, false},
  };
  model.trigrams = {{1, 2, 3, -0.4f, 0.0f, false}};

  std::unique_ptr<NgramTokenizer> holder;
  std::string error;
  NgramStatus status = NgramTokenizer::create(NgramTokenization::Word, "en", nullptr, NgramJiebaPaths{},
                                              holder, &error);
  check(status == NgramStatus::Ok, "tokenizer create");
  model.fingerprintAlgo = ngramFingerprintAlgo();
  model.fingerprint = holder->fingerprint();
  return model;
}

std::unique_ptr<NgramScoringEngine> buildEngine(std::string bytes, const NgramTokenizer& tokenizer) {
  std::unique_ptr<NgramScoringEngine> engine;
  std::string error;
  NgramStatus status = NgramScoringEngine::create(bytes, tokenizer, engine, &error);
  check(status == NgramStatus::Ok, "engine create");
  if (status != NgramStatus::Ok) std::fprintf(stderr, "  create error: %s\n", error.c_str());
  return engine;
}

}  // namespace

int main() {
  NgramModel model = makeModel();
  std::string bytes;
  std::string error;
  check(writeNgram1(model, bytes, &error) == NgramStatus::Ok, "write");
  check(bytes.size() % 8 == 0, "file size is 8-byte aligned");
  check(bytes.compare(0, 4, "NGM1") == 0, "magic");

  NgramModel parsed;
  check(parseNgram1(bytes, parsed, &error) == NgramStatus::Ok, "parse round trip");
  check(parsed.order == 3 && parsed.vocabSize == 4, "header fields");
  check(parsed.vocab[2] == "b", "vocab payload");
  check(parsed.bigrams.size() == 2 && parsed.bigrams[0].ctx0 == 1 && parsed.bigrams[0].id == 2,
        "bigram table");
  check(parsed.trigrams.size() == 1 && parsed.trigrams[0].ctx1 == 2, "trigram table");

  // Trailing bytes / bad hash / non-zero gap must all be rejected.
  {
    std::string trailing = bytes;
    trailing.push_back('x');
    NgramModel ignored;
    check(parseNgram1(trailing, ignored, &error) == NgramStatus::ModelLoadFailed, "trailing bytes rejected");

    std::string hashBroken = bytes;
    // vocabHash sits at header offset 32..39; flip one byte.
    hashBroken[33] = static_cast<char>(hashBroken[33] ^ 0x01);
    check(parseNgram1(hashBroken, ignored, &error) == NgramStatus::ModelLoadFailed, "vocabHash mismatch rejected");

    std::string gap = bytes;
    const size_t directoryEnd = 48 + 5 * 16;
    std::uint32_t firstOffset = 0;
    std::memcpy(&firstOffset, gap.data() + 48 + 4, 4);
    if (firstOffset > directoryEnd) {
      gap[directoryEnd] = 'z';
      check(parseNgram1(gap, ignored, &error) == NgramStatus::ModelLoadFailed, "non-zero gap rejected");
    }
  }

  // Unsorted bigrams / duplicate keys are rejected by the writer.
  {
    NgramModel bad = model;
    bad.bigrams.push_back(bad.bigrams.front());
    check(writeNgram1(bad, bytes, &error) == NgramStatus::ModelLoadFailed, "duplicate bigram rejected");
  }

  std::unique_ptr<NgramTokenizer> tokenizer;
  check(NgramTokenizer::create(NgramTokenization::Word, "en", nullptr, NgramJiebaPaths{}, tokenizer, &error) ==
            NgramStatus::Ok,
        "word tokenizer");
  check(tokenizer->fingerprint() == model.fingerprint, "fingerprint matches model");

  std::string good;
  check(writeNgram1(model, good, &error) == NgramStatus::Ok, "rewrite model");
  auto engine = buildEngine(good, *tokenizer);
  check(engine != nullptr, "engine built");
  if (engine == nullptr) {
    std::fprintf(stderr, "SUMMARY total=%d failed=%d\n", 0, g_failures);
    return g_failures == 0 ? 0 : 1;
  }

  check(near(engine->score({"a"}, "b"), -0.5f), "bigram hit");
  check(near(engine->score({"a", "b"}, "c"), -0.4f), "trigram hit");
  check(near(engine->score({"a"}, "c"), -1.5f), "backoff bow + unigram");
  check(near(engine->score({}, "b"), -0.7f), "unigram only");
  check(near(engine->score({"zzz"}, "b"), -0.7f), "OOV context normalised to <unk>");
  check(near(engine->score({"a"}, "zzz"), -5.3f), "OOV next uses unk bow plus unk unigram");
  check(near(engine->scoreSequence({"a"}, {"b", "c"}), -0.9f), "sequence accumulates both tokens");

  // Tokenization contract: word:zh against a word:en model is a mismatch.
  {
    std::unique_ptr<NgramTokenizer> zh;
    NgramTokenizer::create(NgramTokenization::Word, "zh", nullptr, NgramJiebaPaths{}, zh, &error);
    std::unique_ptr<NgramScoringEngine> mismatch;
    check(NgramScoringEngine::create(good, *zh, mismatch, &error) == NgramStatus::ContractMismatch,
          "tokenization mismatch rejected");
  }

  // word splitter and code-point units.
  {
    std::unique_ptr<NgramTokenizer> word;
    NgramTokenizer::create(NgramTokenization::Word, "en", nullptr, NgramJiebaPaths{}, word, &error);
    std::vector<std::string> tokens;
    check(word->tokenize("don't stop", tokens, &error) == NgramStatus::Ok && tokens.size() == 2 &&
              tokens[0] == "don't" && tokens[1] == "stop",
          "word splitter apostrophe");

    std::unique_ptr<NgramTokenizer> chars;
    NgramTokenizer::create(NgramTokenization::Char, "", nullptr, NgramJiebaPaths{}, chars, &error);
    check(chars->tokenize("a😀", tokens, &error) == NgramStatus::Ok && tokens.size() == 2 &&
              tokens[1] == "😀",
          "char unit is one code point");
  }

  // Writer accepts order-2 models without a trigram section.
  {
    NgramModel order2 = model;
    order2.order = 2;
    order2.trigrams.clear();
    order2.bigrams[0].hasBow = true;
    order2.bigrams[1].hasBow = true;
    order2.unigrams[1].hasBow = true;
    check(writeNgram1(order2, bytes, &error) == NgramStatus::ModelLoadFailed,
          "highest-order bow must be zero");
    order2.bigrams[0].hasBow = false;
    order2.bigrams[1].hasBow = false;
    check(writeNgram1(order2, bytes, &error) == NgramStatus::Ok, "order 2 write");
    check(parseNgram1(bytes, parsed, &error) == NgramStatus::Ok && parsed.order == 2, "order 2 parse");
  }

  if (g_failures == 0) std::fprintf(stderr, "ngram_test ok\n");
  return g_failures == 0 ? 0 : 1;
}
