// Standalone checks for the fastText LID adapter (§8.9 / §15.3).
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/lid_adapter_test
//
// The model is trained here from a synthetic corpus so no binary fixture has to
// be committed: a supervised fastText model is just probabilities over labels,
// and two languages are enough to prove the label mapping and ranking.

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "TextErrors.hpp"
#include "args.h"
#include "fasttext.h"
#include "lid/fasttext_lid_adapter.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void expectTrue(bool actual, const char* what, int line) {
  if (!actual) {
    std::printf("  FAIL %s (line %d)\n", what, line);
    ++g_failures;
  }
}

void expectSize(size_t actual, size_t expected, const char* what, int line) {
  if (actual != expected) {
    std::printf("  FAIL %s (line %d): got %zu, want %zu\n", what, line, actual, expected);
    ++g_failures;
  }
}

void expectText(const std::string& actual, const std::string& expected, const char* what, int line) {
  if (actual != expected) {
    std::printf("  FAIL %s (line %d): got \"%s\", want \"%s\"\n", what, line, actual.c_str(), expected.c_str());
    ++g_failures;
  }
}

void expectGreater(double actual, double threshold, const char* what, int line) {
  if (!(actual > threshold)) {
    std::printf("  FAIL %s (line %d): got %f, want > %f\n", what, line, actual, threshold);
    ++g_failures;
  }
}

#define EXPECT_TRUE(a) expectTrue((a), #a, __LINE__)
#define EXPECT_SIZE(a, b) expectSize((a), (b), #a, __LINE__)
#define EXPECT_TEXT(a, b) expectText((a), (b), #a, __LINE__)
#define EXPECT_GREATER(a, b) expectGreater((a), (b), #a, __LINE__)

// Trains a two-language supervised model on a synthetic corpus and returns
// its serialised bytes, exercising the same loader a .ftz model goes through.
std::string trainTinyModel() {
  const std::string corpusPath = "/tmp/nitro_lid_corpus.txt";
  {
    std::ofstream corpus(corpusPath);
    for (int repeat = 0; repeat < 200; repeat++) {
      corpus << "__label__en hello world good morning how are you\n";
      corpus << "__label__fr bonjour le monde bonne journee comment allez vous\n";
    }
  }

  fasttext::Args args;
  args.model = fasttext::model_name::sup;
  args.loss = fasttext::loss_name::softmax;
  args.epoch = 25;
  args.lr = 0.5;
  args.dim = 10;
  args.wordNgrams = 1;
  args.minCount = 1;
  args.bucket = 1000;
  args.thread = 1;
  args.verbose = 0;
  args.input = corpusPath;
  args.output = "/tmp/nitro_lid_tiny";

  fasttext::FastText model;
  model.train(args);

  // saveModel takes a path, so the bytes are read back to feed the adapter the
  // same in-memory route a bundled .ftz goes through.
  model.saveModel("/tmp/nitro_lid_tiny.bin");
  std::ifstream saved("/tmp/nitro_lid_tiny.bin", std::ios::binary);
    std::string bytes((std::istreambuf_iterator<char>(saved)), std::istreambuf_iterator<char>());
  return bytes;
}

void testPredictsLanguage() {
  const std::string bytes = trainTinyModel();
  EXPECT_TRUE(!bytes.empty());

  const auto adapter = FasttextLidAdapter::create(bytes);
  const auto english = adapter->predict("hello world good morning", 1);
  EXPECT_SIZE(english.size(), 1);
  EXPECT_TEXT(english[0].code, "en");
  EXPECT_GREATER(english[0].score, 0.5);

  const auto french = adapter->predict("bonjour le monde", 1);
  EXPECT_SIZE(french.size(), 1);
  EXPECT_TEXT(french[0].code, "fr");
}

void testTopKAndOrdering() {
  const auto bytes = trainTinyModel();
  const auto adapter = FasttextLidAdapter::create(bytes);
  const auto both = adapter->predict("hello world", 2);
  EXPECT_TRUE(both.size() >= 2);
  // Highest probability first.
  EXPECT_TRUE(both[0].score >= both[1].score);
  // Out-of-range topK is simply nothing to return.
  EXPECT_SIZE(adapter->predict("hello", 0).size(), 0);
}

void testUnknownLabelFallsBack() {
  // A model trained with a non-ISO label must not be reported as a language.
  const std::string corpusPath = "/tmp/nitro_lid_corpus2.txt";
  {
    std::ofstream corpus(corpusPath);
    for (int repeat = 0; repeat < 50; repeat++) {
      corpus << "__label__notalanguage sample text\n";
      corpus << "__label__en other text\n";
    }
  }
  fasttext::Args args;
  args.model = fasttext::model_name::sup;
  args.loss = fasttext::loss_name::softmax;
  args.epoch = 25;
  args.dim = 10;
  args.wordNgrams = 1;
  args.minCount = 1;
  args.bucket = 1000;
  args.thread = 1;
  args.verbose = 0;
  args.input = corpusPath;
  args.output = "/tmp/nitro_lid_tiny2";

  fasttext::FastText model;
  model.train(args);
  model.saveModel("/tmp/nitro_lid_tiny2.bin");
  std::ifstream saved("/tmp/nitro_lid_tiny2.bin", std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(saved)), std::istreambuf_iterator<char>());

  const auto adapter = FasttextLidAdapter::create(bytes);
  const auto hits = adapter->predict("sample text", 1);
  EXPECT_SIZE(hits.size(), 1);
  EXPECT_TEXT(hits[0].code, "und");
}

void testRejectsNonSupervisedModel() {
  bool threw = false;
  try {
    FasttextLidAdapter::create("this is not a fastText model at all");
  } catch (const TextException& error) {
    threw = error.code() == TextErrorCode::ModelLoadFailed || error.code() == TextErrorCode::ModelContractMismatch;
  }
  EXPECT_TRUE(threw);
}

}  // namespace

int main() {
  testPredictsLanguage();
  testTopKAndOrdering();
  testUnknownLabelFallsBack();
  testRejectsNonSupervisedModel();

  if (g_failures == 0) {
    std::printf("lid_adapter_test: all checks passed\n");
    return 0;
  }
  std::printf("lid_adapter_test: %d failure(s)\n", g_failures);
  return 1;
}
