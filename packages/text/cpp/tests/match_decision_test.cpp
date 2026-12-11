// The rules of §8.3 that a caller cannot check from the outside, each pinned by
// a case that a plausible but wrong implementation would fail:
//
//   - contradiction is bound to the best reference, not taken across all of
//     them. References may contradict each other, so the max-over-references
//     reading turns a correct answer into a wrong one; the bus/train case below
//     is exactly that.
//   - a tie in entailment goes to the lowest index, so the same input produces
//     the same reference on both platforms and `score` is reproducible.
//   - the label ladder is a gate order, not a score: contradiction is checked
//     before equivalent, so a model that reports both lands on contradiction.
//   - thresholds are validated as a triple. `partial > equivalent` is rejected
//     because it makes the partial band unreachable - a configuration that
//     looks applied and cannot fire.

#include <cmath>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include "model/MatchDecision.hpp"

using namespace nitro::onnx::text::model;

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

bool near(double a, double b) { return std::fabs(a - b) < 1e-9; }

PairJudgement pair(double f, double b, double cf = 0.0, double cb = 0.0) {
  PairJudgement judgement;
  judgement.forwardEntailment = f;
  judgement.backwardEntailment = b;
  judgement.forwardContradiction = cf;
  judgement.backwardContradiction = cb;
  return judgement;
}

const MatchThresholds kDefaults{};  // 0.90 / 0.75 / 0.40

void testThresholdValidation() {
  check(!validateThresholds(kDefaults).has_value(), "the built-in triple is valid");

  MatchThresholds inverted;
  inverted.partial = 0.80;
  inverted.equivalent = 0.70;
  const auto invertedError = validateThresholds(inverted);
  check(invertedError.has_value(), "partial > equivalent is rejected");
  check(invertedError.value_or("").find("unreachable") != std::string::npos,
        "the message says why: the partial band would be unreachable");

  MatchThresholds equal = kDefaults;
  equal.partial = equal.equivalent;
  check(!validateThresholds(equal).has_value(),
        "partial == equivalent is legal; the low band is shadowed, not invalid");

  MatchThresholds outOfRange;
  outOfRange.contradiction = 1.5;
  check(validateThresholds(outOfRange).has_value(), "contradiction above 1 is rejected");

  MatchThresholds negative;
  negative.partial = -0.1;
  check(validateThresholds(negative).has_value(), "a negative threshold is rejected");

  MatchThresholds boundaries;
  boundaries.contradiction = 0.0;
  boundaries.equivalent = 1.0;
  boundaries.partial = 0.0;
  check(!validateThresholds(boundaries).has_value(),
        "0 and 1 are legal boundaries: absurd behaviour, not an invalid config");
}

void testThresholdPriority() {
  MatchThresholds call{0.5, 0.45, 0.2};
  MatchThresholds catalog{0.8, 0.6, 0.3};

  const auto fromCall = resolveThresholds(call, catalog);
  check(fromCall.source == ThresholdSource::Call, "call thresholds win over the catalog");
  check(near(fromCall.values.contradiction, 0.5), "the call triple is used whole, not merged");

  const auto fromCatalog = resolveThresholds(std::nullopt, catalog);
  check(fromCatalog.source == ThresholdSource::Catalog, "the catalog is used when the call omits it");
  check(near(fromCatalog.values.equivalent, 0.6), "the catalog triple is used whole");

  const auto fromBuiltin = resolveThresholds(std::nullopt, std::nullopt);
  check(fromBuiltin.source == ThresholdSource::Builtin, "no catalog entry falls back to builtin");
  check(near(fromBuiltin.values.contradiction, 0.90) && near(fromBuiltin.values.equivalent, 0.75) &&
            near(fromBuiltin.values.partial, 0.40),
        "the built-in triple is 0.90 / 0.75 / 0.40");

  check(std::string(toString(ThresholdSource::Call)) == "call" &&
            std::string(toString(ThresholdSource::Builtin)) == "builtin",
        "threshold sources serialize to the wire names");
}

void testBestReferenceBoundContradiction() {
  // §8.3: reference 0 is the right answer, reference 1 contradicts it. The
  // candidate answers reference 0 perfectly.
  std::vector<PairJudgement> pairs;
  pairs.push_back(pair(0.95, 0.96, 0.01, 0.02));  // "went by bus"
  pairs.push_back(pair(0.10, 0.05, 0.93, 0.90));  // "went by train"
  const MatchDecision decision = decide(pairs, kDefaults);

  check(decision.bestIndex == 0, "the best reference is the one that entails, not the loudest one");
  check(decision.label == MatchLabel::Equivalent,
        "a contradiction from another reference does not decide the label");
  check(near(decision.score, 0.95), "score is the min of the two entailment directions");

  // Same numbers, but the contradiction sits on the best reference: now it is a
  // conflict and the gate fires.
  std::vector<PairJudgement> conflicting;
  conflicting.push_back(pair(0.95, 0.96, 0.93, 0.10));
  const MatchDecision gated = decide(conflicting, kDefaults);
  check(gated.label == MatchLabel::Contradiction,
        "contradiction on the best reference is a gate, not a penalty");
}

void testArgmaxTieBreak() {
  std::vector<PairJudgement> pairs;
  pairs.push_back(pair(0.60, 0.60));
  pairs.push_back(pair(0.60, 0.60));
  pairs.push_back(pair(0.30, 0.30));
  const MatchDecision decision = decide(pairs, kDefaults);

  check(decision.bestIndex == 0, "a tie keeps the lowest index");
  check(near(decision.score, 0.60), "the tied score is the shared value");

  // A tie at the topK-style boundary must not fan out either.
  std::vector<PairJudgement> reversed;
  reversed.push_back(pair(0.10, 0.10));
  reversed.push_back(pair(0.60, 0.60));
  reversed.push_back(pair(0.70, 0.70));
  check(decide(reversed, kDefaults).bestIndex == 2,
        "strictly greater wins over an equal earlier index");

  std::vector<PairJudgement> exactTie;
  exactTie.push_back(pair(0.20, 0.70));  // min 0.20
  exactTie.push_back(pair(0.50, 0.50));  // min 0.50
  check(decide(exactTie, kDefaults).bestIndex == 1,
        "the ranking uses min(f, b), not the larger direction");
}

void testLabelLadder() {
  std::vector<PairJudgement> pairs{pair(0.99, 0.99)};
  check(decide(pairs, kDefaults).label == MatchLabel::Equivalent, "0.99 clears equivalent");

  std::vector<PairJudgement> partial{pair(0.50, 0.55)};
  check(decide(partial, kDefaults).label == MatchLabel::Partial, "0.50 lands in partial");

  std::vector<PairJudgement> unrelated{pair(0.10, 0.90)};
  check(decide(unrelated, kDefaults).label == MatchLabel::Unrelated,
        "one strong direction alone is not enough");

  MatchThresholds strict;
  strict.contradiction = 1.0;
  std::vector<PairJudgement> almostContradiction{pair(0.10, 0.10, 0.999, 0.999)};
  check(decide(almostContradiction, strict).label == MatchLabel::Unrelated,
        "contradiction 1.0 needs exactly 1, so it never fires on a probability");

  MatchThresholds eager;
  eager.contradiction = 0.0;
  std::vector<PairJudgement> anyInput{pair(0.99, 0.99)};
  check(decide(anyInput, eager).label == MatchLabel::Contradiction,
        "contradiction 0.0 fires on anything that reached the model");
}

void testTruncationAggregation() {
  std::vector<PairJudgement> pairs;
  PairJudgement first = pair(0.90, 0.90);
  first.referenceTruncated = true;
  PairJudgement second = pair(0.20, 0.20);
  pairs.push_back(first);
  pairs.push_back(second);

  const MatchDecision decision = decide(pairs, kDefaults);
  check(decision.referenceTruncated, "any reference truncated makes the summary true");
  check(!decision.answerTruncated, "the answer side stays false here");
  check(decision.perReference[0].referenceTruncated && !decision.perReference[1].referenceTruncated,
        "per-reference truncation is preserved: the summary cannot say which one");

  std::vector<PairJudgement> none{pair(0.5, 0.5)};
  check(!decide(none, kDefaults).referenceTruncated &&
            !decide(none, kDefaults).answerTruncated,
        "no truncation anywhere stays false");
}

void testNoReference() {
  const MatchDecision decision = decide({}, kDefaults);
  check(decision.label == MatchLabel::Unrelated, "no reference means unrelated");
  check(decision.bestIndex == -1, "no reference means no best index");
  check(near(decision.score, 0.0), "no reference means score 0");
  check(decision.perReference.empty(), "no reference means an empty per-reference list");
}

}  // namespace

int main() {
  testThresholdValidation();
  testThresholdPriority();
  testBestReferenceBoundContradiction();
  testArgmaxTieBreak();
  testLabelLadder();
  testTruncationAggregation();
  testNoReference();

  std::printf("match_decision_test: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}