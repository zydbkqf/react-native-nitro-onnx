#pragma once

#include <optional>
#include <string>
#include <vector>

namespace nitro::onnx::text::model {

// P2-gaps §8.3 / §8.4: the part of the semantic matcher that has no tensor in
// it. Keeping the decision here rather than inside the Nitro object is what
// makes the rules testable without a model: the three that are easy to get
// wrong (threshold priority, argmax tie-break, contradiction bound to the best
// reference) are all pure functions of numbers that a test can supply.

struct MatchThresholds {
  double contradiction = 0.90;
  double equivalent = 0.75;
  double partial = 0.40;
};

// Where the triple in force came from. Single-valued on purpose: §8.4 forbids
// per-field overrides, so a triple is never assembled from two layers.
enum class ThresholdSource { Call, Catalog, Builtin };

struct ResolvedThresholds {
  MatchThresholds values;
  ThresholdSource source = ThresholdSource::Builtin;
};

enum class MatchLabel { Equivalent, Partial, Contradiction, Unrelated };

const char* toString(MatchLabel label);
const char* toString(ThresholdSource source);

// Raw model output for one (reference, answer) pair, both directions.
struct PairJudgement {
  double forwardEntailment = 0.0;      // reference => answer
  double backwardEntailment = 0.0;     // answer => reference
  double forwardContradiction = 0.0;
  double backwardContradiction = 0.0;
  bool answerTruncated = false;
  bool referenceTruncated = false;
};

struct ReferenceJudgement {
  int index = 0;
  double entailment = 0.0;     // min(f, b)
  double contradiction = 0.0;  // max(cf, cb)
  bool answerTruncated = false;
  bool referenceTruncated = false;
};

struct MatchDecision {
  MatchLabel label = MatchLabel::Unrelated;
  double score = 0.0;
  // -1 when no reference was judged at all (empty answer, or an empty
  // reference list): the two cases where `argmax` does not exist.
  int bestIndex = -1;
  std::vector<ReferenceJudgement> perReference;
  bool answerTruncated = false;
  bool referenceTruncated = false;
};

// `0 <= contradiction <= 1`, `0 <= partial <= equivalent <= 1`. Returns the
// first violation, or nullopt. The order is part of the contract: `partial >
// equivalent` would make the partial band unreachable, which the caller cannot
// detect from results alone.
std::optional<std::string> validateThresholds(const MatchThresholds& thresholds);

// Call wins over catalog, catalog over the built-in triple. An absent catalog
// entry is `nullopt`; this build ships no catalog, so in practice the source is
// Call or Builtin until one exists.
ResolvedThresholds resolveThresholds(const std::optional<MatchThresholds>& call,
                                     const std::optional<MatchThresholds>& catalog);

// §8.3: s_i = min(f, b), argmax with ties going to the lowest index, and the
// contradiction gate taken from that same reference - never from another one,
// because references may contradict each other.
MatchDecision decide(const std::vector<PairJudgement>& pairs, const MatchThresholds& thresholds);

}  // namespace nitro::onnx::text::model