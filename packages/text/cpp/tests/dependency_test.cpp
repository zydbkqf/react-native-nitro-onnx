// §5.4: token alignment, tree decoding and §3.12 sentence batching.
// Pure logic; the ONNX engine and the Spike gate are outside this test.

#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "base/sentence_break.hpp"
#include "dependency/DependencyAligner.hpp"
#include "dependency/DependencyBatcher.hpp"
#include "dependency/DependencyDecoder.hpp"
#include "dependency/DependencyLabels.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

constexpr float kLow = -std::numeric_limits<float>::infinity();

std::vector<float> scores(size_t n, float fill) { return std::vector<float>(n * (n + 1), fill); }

void setScore(std::vector<float>& table, size_t n, size_t row, size_t column, float value) {
  table[row * (n + 1) + column] = value;
}

DependencyLabelSet labels() {
  DependencyLabelSet set;
  set.deprel = {"root", "nsubj", "obj", "advmod"};
  set.upos = {"NOUN", "VERB", "ADJ"};
  return set;
}

DependencySentence makeSentence(size_t n) {
  DependencySentence sentence;
  sentence.start = 0;
  sentence.end = static_cast<int32_t>(n * 2);
  for (size_t i = 0; i < n; ++i) {
    DependencyTokenSpan token;
    token.text = "w" + std::to_string(i);
    token.start = static_cast<int32_t>(i * 2);
    token.end = static_cast<int32_t>(i * 2 + 1);
    sentence.tokens.push_back(token);
  }
  return sentence;
}

void testAligner() {
  const std::string text = "Hello, world. ...";
  const auto breaks = splitSentences(text);
  check(breaks.status == SentenceBreakStatus::Ok, "aligner sentence split");
  const auto aligned = alignDependencyTokens(text, breaks.spans);
  check(aligned.status == DependencyAlignStatus::Ok, "aligner status");
  check(aligned.sentences.size() == 1, "punctuation-only sentence produces no tree slot");
  if (aligned.sentences.empty()) return;
  const auto& sentence = aligned.sentences.front();
  check(sentence.tokens.size() == 2, "comma and period dropped");
  check(sentence.tokens[0].text == "Hello", "token 0 text");
  check(text.substr(sentence.tokens[0].start, sentence.tokens[0].end - sentence.tokens[0].start) == "Hello",
        "token 0 slices back");
  check(sentence.tokens[1].text == "world", "token 1 text");
  check(sentence.start == 0, "sentence start");

  // A CJK sentence keeps its words and drops the ideographic full stop.
  const std::string cjk = "我爱北京。";
  const auto cjkBreaks = splitSentences(cjk);
  const auto cjkAligned = alignDependencyTokens(cjk, cjkBreaks.spans);
  check(cjkAligned.status == DependencyAlignStatus::Ok, "cjk aligner status");
  check(cjkAligned.sentences.size() == 1 && cjkAligned.sentences[0].tokens.size() == 1,
        "cjk word survives punctuation filtering");

  // Overlapping or out-of-range spans are caller bugs, not text bugs.
  std::vector<SentenceSpan> bad = {{0, 5}, {3, 9}};
  const auto badAligned = alignDependencyTokens("abcdef", bad);
  check(badAligned.status == DependencyAlignStatus::InvalidSpan, "overlapping spans rejected");

  std::vector<SentenceSpan> negative = {{-1, 3}};
  check(alignDependencyTokens("abc", negative).status == DependencyAlignStatus::InvalidSpan,
        "negative start rejected");
}

void testDecoderSimpleTree() {
  const auto sentence = makeSentence(3);
  std::vector<float> arcs = scores(3, kLow);
  setScore(arcs, 3, 0, 0, 5.0f);   // w0 -> ROOT
  setScore(arcs, 3, 1, 1, 4.0f);   // w1 -> w0
  setScore(arcs, 3, 2, 1, 3.0f);   // w2 -> w0
  const std::vector<int32_t> rel = {0, 1, 2};

  const auto decoded = decodeDependencySentence(sentence, arcs, rel, nullptr, labels(), 0);
  check(decoded.status == DependencyDecodeStatus::Ok, "simple decode ok");
  check(decoded.tree.tokens.size() == 3, "three nodes");
  check(decoded.tree.tokens[0].head == 0, "root head");
  check(decoded.tree.tokens[1].head == 1, "w1 head");
  check(decoded.tree.tokens[2].head == 1, "w2 head");
  check(decoded.tree.tokens[1].deprel == "nsubj", "deprel mapped");
  check(!decoded.tree.tokens[1].upos.has_value(), "upos null without a upos head");
  check(decoded.tree.tokens[0].index == 1 && decoded.tree.tokens[2].index == 3, "1-based indices");
  check(decoded.tree.tokens[2].start == 4 && decoded.tree.tokens[2].end == 5, "offsets preserved");
}

void testSelfMask() {
  const auto sentence = makeSentence(2);
  std::vector<float> arcs = scores(2, kLow);
  setScore(arcs, 2, 0, 0, 2.0f);
  setScore(arcs, 2, 1, 2, 100.0f);  // self loop must be ignored
  setScore(arcs, 2, 1, 1, 1.0f);
  const std::vector<int32_t> rel = {0, 1};

  const auto decoded = decodeDependencySentence(sentence, arcs, rel, nullptr, labels(), 0);
  check(decoded.status == DependencyDecodeStatus::Ok, "self mask ok");
  check(decoded.tree.tokens[1].head == 1, "self loop masked");
}

void testForcedRoot() {
  const auto sentence = makeSentence(3);
  std::vector<float> arcs = scores(3, kLow);
  setScore(arcs, 3, 0, 2, 5.0f);  // 1 -> 2
  setScore(arcs, 3, 1, 3, 5.0f);  // 2 -> 3
  setScore(arcs, 3, 2, 1, 5.0f);  // 3 -> 1 closes a cycle with no ROOT
  setScore(arcs, 3, 2, 0, 3.0f);  // only this row likes ROOT
  const std::vector<int32_t> rel = {1, 2, 3};

  const auto decoded = decodeDependencySentence(sentence, arcs, rel, nullptr, labels(), 0);
  check(decoded.status == DependencyDecodeStatus::Ok, "forced root ok");
  check(decoded.tree.tokens[2].head == 0, "best root candidate forced");
  check(isSingleRootedTree({decoded.tree.tokens[0].head, decoded.tree.tokens[1].head,
                            decoded.tree.tokens[2].head}),
        "forced root yields a single-rooted tree");
}

void testCycleBreak() {
  const auto sentence = makeSentence(3);
  std::vector<float> arcs = scores(3, kLow);
  setScore(arcs, 3, 0, 2, 5.0f);  // w0 -> w1
  setScore(arcs, 3, 1, 1, 5.0f);  // w1 -> w0, cycle
  setScore(arcs, 3, 1, 3, 4.5f);  // second best is w2, which reaches ROOT
  setScore(arcs, 3, 2, 0, 6.0f);  // w2 -> ROOT keeps the cycle alive
  const std::vector<int32_t> rel = {1, 2, 3};

  const auto decoded = decodeDependencySentence(sentence, arcs, rel, nullptr, labels(), 0);
  check(decoded.status == DependencyDecodeStatus::Ok, "cycle break ok");
  const std::vector<int32_t> heads = {decoded.tree.tokens[0].head, decoded.tree.tokens[1].head,
                                      decoded.tree.tokens[2].head};
  check(isSingleRootedTree(heads), "cycle resolved into a tree");
  check(decoded.tree.tokens[1].head == 3, "least committed node moved to its next best head");
}

void testFailures() {
  const auto sentence = makeSentence(3);
  std::vector<float> arcs = scores(3, kLow);
  const std::vector<int32_t> rel = {0, 1, 2};

  check(decodeDependencySentence(makeSentence(0), {}, {}, nullptr, labels(), 0).status ==
            DependencyDecodeStatus::EmptySentence,
        "empty sentence rejected");
  check(decodeDependencySentence(sentence, arcs, rel, nullptr, labels(), 2).status ==
            DependencyDecodeStatus::TokenLimitExceeded,
        "token limit");
  check(decodeDependencySentence(sentence, std::vector<float>(7, kLow), rel, nullptr, labels(), 0).status ==
            DependencyDecodeStatus::ShapeMismatch,
        "arc shape mismatch");
  check(decodeDependencySentence(sentence, arcs, {0, 1, 9}, nullptr, labels(), 0).status ==
            DependencyDecodeStatus::LabelOutOfRange,
        "deprel id out of range");
  const std::vector<float> unusable(3 * 4, -std::numeric_limits<float>::infinity());
  check(decodeDependencySentence(sentence, unusable, rel, nullptr, labels(), 0).status ==
            DependencyDecodeStatus::NoValidHead,
        "all scores unusable");

  const std::vector<int32_t> upos = {0, 1, 7};
  check(decodeDependencySentence(sentence, arcs, rel, &upos, labels(), 0).status ==
            DependencyDecodeStatus::LabelOutOfRange,
        "upos id out of range");

  std::vector<float> nan = scores(3, std::numeric_limits<float>::quiet_NaN());
  check(decodeDependencySentence(sentence, nan, rel, nullptr, labels(), 0).status ==
            DependencyDecodeStatus::NoValidHead,
        "nan scores rejected");

}

void testUposAndTies() {
  const auto sentence = makeSentence(3);
  std::vector<float> arcs = scores(3, kLow);
  setScore(arcs, 3, 0, 0, 1.0f);
  setScore(arcs, 3, 1, 1, 1.0f);  // tie with w2 below: the smaller head id wins
  setScore(arcs, 3, 1, 3, 1.0f);
  setScore(arcs, 3, 2, 1, 1.0f);
  const std::vector<int32_t> upos = {0, 1, 2};

  const auto decoded = decodeDependencySentence(sentence, arcs, {0, 1, 2}, &upos, labels(), 0);
  check(decoded.status == DependencyDecodeStatus::Ok, "upos decode ok");
  check(decoded.tree.tokens[1].head == 1, "tie resolves to the smaller head id");
  check(decoded.tree.tokens[1].upos.has_value() && decoded.tree.tokens[1].upos.value() == "VERB",
        "upos mapped");
}

void testLabels() {
  DependencyLabelSet parsed;
  const char* json =
      "{\"fix_len\":20,\"rel_vocab\":{\"root\":0,\"nsubj\":1,\"obj\":2},"
      "\"pos_vocab\":{\"NOUN\":0,\"VERB\":1}}";
  check(parseDependencyLabels(json, parsed) == DependencyLabelStatus::Ok, "labels ok");
  check(parsed.deprel.size() == 3 && parsed.deprel[1] == "nsubj", "rel ids index by value");
  check(parsed.upos.size() == 2 && parsed.upos[0] == "NOUN", "upos ids index by value");

  const DependencyLabelSet before = parsed;
  check(parseDependencyLabels("{\"rel_vocab\":{\"root\":0,\"nsubj\":1}}", parsed) ==
            DependencyLabelStatus::MissingPosVocab,
        "missing pos_vocab");
  check(parseDependencyLabels("{\"rel_vocab\":{\"root\":0,\"nsubj\":0}}", parsed) ==
            DependencyLabelStatus::DuplicateId,
        "duplicate id");
  check(parseDependencyLabels("{\"rel_vocab\":{\"root\":0,\"nsubj\":2}}", parsed) ==
            DependencyLabelStatus::NonDenseIds,
        "dense ids required");
  check(parseDependencyLabels("{\"rel_vocab\":{\"root\":}}", parsed) ==
            DependencyLabelStatus::InvalidJson,
        "invalid json");
  // A failed parse leaves the caller's table untouched.
  check(parsed.deprel == before.deprel, "failure does not mutate output");
}

void testBatcher() {
  const auto plan = planDependencyBatches({3, 4, 5, 6, 7}, 2);
  check(plan.batches.size() == 3, "three batches");
  check(plan.batches[0].size() == 2 && plan.batches[0][0] == 0 && plan.batches[0][1] == 1, "first batch");
  check(plan.batches[2].size() == 1 && plan.batches[2][0] == 4, "tail batch keeps order");
  check(planDependencyBatches({}, 2).batches.empty(), "empty input");
  check(planDependencyBatches({1, 2}, 0).batches.empty(), "zero batch size");
}

}

int main() {
  testAligner();
  testDecoderSimpleTree();
  testSelfMask();
  testForcedRoot();
  testCycleBreak();
  testFailures();
  testUposAndTies();
  testBatcher();
  testLabels();

  if (g_failures == 0) {
    std::printf("dependency_test: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "dependency_test: %d failure(s)\n", g_failures);
  return 1;
}
