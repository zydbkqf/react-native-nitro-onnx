// The greedy loop and its two endings. What is worth testing here is not
// "argmax picks the biggest number" - it is every way the loop can claim a
// success it did not have: a tie broken by float order, a NaN winner, a
// vocabulary that does not match the catalog, a pad token swallowed to make the
// output look shorter, and a truncated sentence reported as complete.

#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "TextErrors.hpp"
#include "model/Seq2SeqDecode.hpp"

using nitro::onnx::text::GreedyOutcome;
using nitro::onnx::text::GreedySettings;
using nitro::onnx::text::LogitsFn;
using nitro::onnx::text::Seq2SeqFinish;
using nitro::onnx::text::Seq2SeqIds;
using nitro::onnx::text::TextErrorCode;
using nitro::onnx::text::TextException;
using nitro::onnx::text::greedyDecode;
using nitro::onnx::text::seq2SeqFinishName;

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& what) {
  ++checks;
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

GreedySettings settings(std::size_t maxNewTokens, std::size_t vocabSize) {
  GreedySettings value;
  value.ids = Seq2SeqIds{0, 1, 0};  // mT5: start and pad are both 0, eos is 1
  value.maxNewTokens = maxNewTokens;
  value.vocabSize = vocabSize;
  return value;
}

/** Logits where exactly one id wins, built from a script of winning ids. */
LogitsFn script(const std::vector<std::int32_t>& winners, std::size_t vocabSize,
                std::vector<std::vector<std::int32_t>>* seen = nullptr) {
  auto step = std::make_shared<std::size_t>(0);
  return [winners, vocabSize, seen, step](const std::vector<std::int32_t>& fed) {
    if (seen != nullptr) seen->push_back(fed);
    const std::size_t index = std::min(*step, winners.size() - 1);
    ++*step;
    std::vector<float> logits(vocabSize, 0.0f);
    logits[winners[index]] = 10.0f;
    return logits;
  };
}

void expectCode(const std::function<void()>& body, TextErrorCode code, const std::string& what) {
  try {
    body();
  } catch (const TextException& error) {
    check(error.code() == code, what + ": got " + std::string(error.what()));
    return;
  }
  check(false, what + ": threw nothing");
}

void testEndings() {
  {
    const GreedyOutcome outcome = greedyDecode(settings(8, 32), script({5, 6, 1}, 32));
    check(outcome.ids == std::vector<std::int32_t>({5, 6}), "eos ends the decode and is not part of the ids");
    check(outcome.finish == Seq2SeqFinish::Eos, "stopping on eos is reported as eos");
  }
  {
    const GreedyOutcome outcome = greedyDecode(settings(2, 32), script({5, 6, 7}, 32));
    check(outcome.ids == std::vector<std::int32_t>({5, 6}), "the budget stops the decode");
    check(outcome.finish == Seq2SeqFinish::MaxNewTokens, "running out of budget is not reported as eos");
  }
  {
    // The boundary: eos exactly on the last allowed step is still a complete
    // sentence, and calling it truncated would fall back to the original text.
    const GreedyOutcome outcome = greedyDecode(settings(2, 32), script({5, 1}, 32));
    check(outcome.ids == std::vector<std::int32_t>({5}), "eos on the final step keeps the earlier token");
    check(outcome.finish == Seq2SeqFinish::Eos, "eos on the final step is eos, not truncation");
  }
  {
    const GreedyOutcome outcome = greedyDecode(settings(1, 32), script({1}, 32));
    check(outcome.ids.empty(), "an immediate eos produces no ids");
    check(outcome.finish == Seq2SeqFinish::Eos, "an immediate eos is still eos");
  }
}

void testSteps() {
  std::vector<std::vector<std::int32_t>> seen;
  greedyDecode(settings(3, 32), script({4, 5, 1}, 32, &seen));
  check(seen.size() == 3, "one decoder call per step");
  check(seen[0] == std::vector<std::int32_t>({0}), "the first step is fed only decoderStart");
  check(seen[1] == std::vector<std::int32_t>({0, 4}), "the second step sees the first token");
  check(seen[2] == std::vector<std::int32_t>({0, 4, 5}), "the third step sees both");
}

void testTiesAndBadLogits() {
  {
    // Both 3 and 7 score 10; a float-order argmax could return either.
    const LogitsFn tied = [](const std::vector<std::int32_t>&) {
      std::vector<float> logits(16, 0.0f);
      logits[7] = 5.0f;
      logits[3] = 5.0f;
      return logits;
    };
    const GreedyOutcome outcome = greedyDecode(settings(1, 16), tied);
    check(outcome.ids == std::vector<std::int32_t>({3}), "a tie goes to the lowest id");
  }
  {
    const LogitsFn nan = [](const std::vector<std::int32_t>&) {
      std::vector<float> logits(16, 0.0f);
      logits[2] = std::numeric_limits<float>::quiet_NaN();
      return logits;
    };
    expectCode([&] { greedyDecode(settings(2, 16), nan); }, TextErrorCode::ModelContractMismatch,
               "a NaN logit is a contract break");
  }
  {
    const LogitsFn wrongSize = [](const std::vector<std::int32_t>&) { return std::vector<float>(15, 1.0f); };
    expectCode([&] { greedyDecode(settings(2, 16), wrongSize); }, TextErrorCode::ModelContractMismatch,
               "a vocabulary that disagrees with the catalog is a contract break");
  }
  {
    const LogitsFn empty = [](const std::vector<std::int32_t>&) { return std::vector<float>(); };
    expectCode([&] { greedyDecode(settings(1, 16), empty); }, TextErrorCode::ModelContractMismatch,
               "an empty logits row is a contract break");
  }
  {
    GreedySettings noVocab = settings(1, 16);
    noVocab.vocabSize = 0;
    expectCode([&] { greedyDecode(noVocab, script({4}, 16)); }, TextErrorCode::ModelContractMismatch,
               "an undeclared vocabulary cannot be checked, so it is refused");
  }
}

void testPadAndConfig() {
  {
    // mT5's pad is 0, the same id as decoderStart. Emitting it mid-sentence is a
    // bad sentence, not a reason to shorten the output silently.
    const GreedyOutcome outcome = greedyDecode(settings(3, 32), script({0, 8, 1}, 32));
    check(outcome.ids == std::vector<std::int32_t>({0, 8}), "pad is kept as a generated token");
  }
  {
    GreedySettings zero = settings(0, 16);
    expectCode([&] { greedyDecode(zero, script({4}, 16)); }, TextErrorCode::ConfigInvalid,
               "maxNewTokens 0 is a configuration error, not a decode");
  }
  {
    GreedySettings ok = settings(2, 16);
    expectCode([&] { greedyDecode(ok, nullptr); }, TextErrorCode::ConfigInvalid, "a missing step is a config error");
  }
}

void testNames() {
  check(std::string(seq2SeqFinishName(Seq2SeqFinish::Eos)) == "eos", "the wire name of eos");
  check(std::string(seq2SeqFinishName(Seq2SeqFinish::MaxNewTokens)) == "max-new-tokens",
        "the wire name of truncation");
}

}  // namespace

int main() {
  testEndings();
  testSteps();
  testTiesAndBadLogits();
  testPadAndConfig();
  testNames();
  std::printf("%d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}