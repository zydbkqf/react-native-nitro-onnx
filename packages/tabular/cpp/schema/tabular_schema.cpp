#include "schema/tabular_schema.hpp"

#include <unordered_set>

#include "TabularErrors.hpp"

namespace nitro::onnx::tabular::schema {

namespace {

[[noreturn]] void invalid(const std::string& message) {
  throw TabularException(TabularErrorCode::ConfigInvalid, "output binding: " + message);
}

}  // namespace

void validateOutputBinding(const OutputBinding& out) {
  if (out.task == Task::Forecasting) {
    // §16.4: direct multi-step regression vector [N, H]; identity activation,
    // no labels / class axis / positive-class index.
    if (out.kind != OutputKind::Regression) invalid("forecasting output must use kind: regression");
    if (out.activation != Activation::Identity) invalid("forecasting output must use activation: identity");
    if (!out.labels.empty()) invalid("forecasting output must not declare labels");
    if (out.classAxis.has_value()) invalid("forecasting output must not declare classAxis");
    if (out.positiveClassIndex.has_value()) invalid("forecasting output must not declare positiveClassIndex");
    return;
  }

  if (out.task == Task::Regression) {
    // §8.2.2: the regression branch carries no labels / classAxis /
    // positiveClassIndex and no probabilities|logits kind.
    if (out.kind != OutputKind::Regression) invalid("regression output must use kind: regression");
    if (out.activation != Activation::Identity) invalid("regression output must use activation: identity");
    if (!out.labels.empty()) invalid("regression output must not declare labels");
    if (out.positiveClassIndex.has_value()) invalid("regression output must not declare positiveClassIndex");
    return;
  }

  // Classification.
  if (out.labels.empty()) invalid("classification output must declare labels");

  std::unordered_set<std::string> seen;
  for (const auto& label : out.labels) {
    if (!seen.insert(label).second) invalid("labels must be unique (duplicate: \"" + label + "\")");
  }

  const bool singleColumn = out.positiveClassIndex.has_value();
  if (singleColumn) {
    // [N,1] binary: exactly two labels, positiveClassIndex in {0,1}.
    if (out.labels.size() != 2) invalid("single-column binary output requires exactly two labels");
    const auto index = *out.positiveClassIndex;
    if (index != 0 && index != 1) invalid("positiveClassIndex must be 0 or 1");
  } else {
    // [N,2] binary or [N,C] multi-class: no positiveClassIndex allowed.
    if (out.labels.size() < 2) invalid("two/multi-column classification requires at least two labels");
  }

  switch (out.kind) {
    case OutputKind::Probabilities:
      // §8.2.1: probabilities accept identity only; softmax/sigmoid on top of
      // already-probability outputs is rejected.
      if (out.activation != Activation::Identity) {
        invalid("probabilities output must use activation: identity");
      }
      break;
    case OutputKind::Logits:
      if (out.activation == Activation::Identity) {
        invalid("logits output must declare softmax or sigmoid activation");
      }
      if (out.activation == Activation::Sigmoid && !singleColumn) {
        invalid("sigmoid applies to the single-column binary output only");
      }
      if (out.activation == Activation::Softmax && singleColumn) {
        invalid("softmax applies to the two/multi-column output only");
      }
      break;
    case OutputKind::Regression:
      invalid("classification output must not use kind: regression");
  }
}

}  // namespace nitro::onnx::tabular::schema
