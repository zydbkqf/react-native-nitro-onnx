#include "MatchDecision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace nitro::onnx::text::model {

namespace {

bool inUnitRange(double value) { return value >= 0.0 && value <= 1.0; }

std::string number(double value) {
  char buffer[32];
  std::snprintf(buffer, sizeof(buffer), "%.6g", value);
  return buffer;
}

}  // namespace

const char* toString(MatchLabel label) {
  switch (label) {
    case MatchLabel::Equivalent: return "equivalent";
    case MatchLabel::Partial: return "partial";
    case MatchLabel::Contradiction: return "contradiction";
    case MatchLabel::Unrelated: return "unrelated";
  }
  return "unrelated";
}

const char* toString(ThresholdSource source) {
  switch (source) {
    case ThresholdSource::Call: return "call";
    case ThresholdSource::Catalog: return "catalog";
    case ThresholdSource::Builtin: return "builtin";
  }
  return "builtin";
}

std::optional<std::string> validateThresholds(const MatchThresholds& thresholds) {
  if (!inUnitRange(thresholds.contradiction)) {
    return "contradiction must be within [0, 1], got " + number(thresholds.contradiction);
  }
  if (!inUnitRange(thresholds.equivalent)) {
    return "equivalent must be within [0, 1], got " + number(thresholds.equivalent);
  }
  if (!inUnitRange(thresholds.partial)) {
    return "partial must be within [0, 1], got " + number(thresholds.partial);
  }
  if (thresholds.partial > thresholds.equivalent) {
    return "partial (" + number(thresholds.partial) + ") must not exceed equivalent (" +
           number(thresholds.equivalent) + "); the partial band would be unreachable";
  }
  return std::nullopt;
}

ResolvedThresholds resolveThresholds(const std::optional<MatchThresholds>& call,
                                     const std::optional<MatchThresholds>& catalog) {
  if (call.has_value()) return ResolvedThresholds{*call, ThresholdSource::Call};
  if (catalog.has_value()) return ResolvedThresholds{*catalog, ThresholdSource::Catalog};
  return ResolvedThresholds{MatchThresholds{}, ThresholdSource::Builtin};
}

MatchDecision decide(const std::vector<PairJudgement>& pairs, const MatchThresholds& thresholds) {
  MatchDecision decision;
  decision.perReference.reserve(pairs.size());

  for (size_t i = 0; i < pairs.size(); ++i) {
    const PairJudgement& pair = pairs[i];
    ReferenceJudgement judgement;
    judgement.index = static_cast<int>(i);
    judgement.entailment = std::min(pair.forwardEntailment, pair.backwardEntailment);
    judgement.contradiction = std::max(pair.forwardContradiction, pair.backwardContradiction);
    judgement.answerTruncated = pair.answerTruncated;
    judgement.referenceTruncated = pair.referenceTruncated;

    decision.answerTruncated = decision.answerTruncated || pair.answerTruncated;
    decision.referenceTruncated = decision.referenceTruncated || pair.referenceTruncated;
    decision.perReference.push_back(judgement);
  }

  if (decision.perReference.empty()) {
    // No reference was judged, so there is no argmax and no score. The caller
    // reaches this through an empty reference list; an empty answer is
    // short-circuited before any pair runs (§8.5).
    decision.label = MatchLabel::Unrelated;
    decision.score = 0.0;
    decision.bestIndex = -1;
    return decision;
  }

  size_t best = 0;
  for (size_t i = 1; i < decision.perReference.size(); ++i) {
    // Strictly greater only: a tie keeps the earlier index, which is what makes
    // the same input produce the same reference on both platforms.
    if (decision.perReference[i].entailment > decision.perReference[best].entailment) best = i;
  }

  const ReferenceJudgement& winner = decision.perReference[best];
  decision.bestIndex = winner.index;
  decision.score = winner.entailment;

  // Order matters and is fixed: a reference that both entails and contradicts
  // is treated as a conflict rather than let through on the strength of its
  // entailment.
  if (winner.contradiction >= thresholds.contradiction) {
    decision.label = MatchLabel::Contradiction;
  } else if (decision.score >= thresholds.equivalent) {
    decision.label = MatchLabel::Equivalent;
  } else if (decision.score >= thresholds.partial) {
    decision.label = MatchLabel::Partial;
  } else {
    decision.label = MatchLabel::Unrelated;
  }
  return decision;
}

}  // namespace nitro::onnx::text::model