#include "schema/schema_parser.hpp"

#include <cstdlib>
#include <string>

#include "TabularErrors.hpp"
#include "assets/json.hpp"

namespace nitro::onnx::tabular::schema {

namespace {

using assets::JsonValue;

[[noreturn]] void invalid(const std::string& message) {
  throw TabularException(TabularErrorCode::ConfigInvalid, "schema: " + message);
}

const JsonValue* findField(const JsonValue& object, std::string_view key) {
  return object.find(key);
}

const JsonValue& requireField(const JsonValue& object, std::string_view key) {
  const auto* value = findField(object, key);
  if (value == nullptr) invalid("missing field \"" + std::string(key) + "\"");
  return *value;
}

std::string requireString(const JsonValue& object, std::string_view key) {
  const auto& value = requireField(object, key);
  if (!value.isString()) invalid("\"" + std::string(key) + "\" must be a string");
  return value.string();
}

std::optional<std::string> optString(const JsonValue& object, std::string_view key) {
  const auto* value = findField(object, key);
  if (value == nullptr || value->isNull()) return std::nullopt;
  if (!value->isString()) invalid("\"" + std::string(key) + "\" must be a string");
  return value->string();
}

std::vector<std::string> requireStringArray(const JsonValue& object, std::string_view key) {
  const auto& value = requireField(object, key);
  if (!value.isArray()) invalid("\"" + std::string(key) + "\" must be an array");
  std::vector<std::string> out;
  for (const auto& item : value.items()) {
    if (!item.isString()) invalid("\"" + std::string(key) + "\" entries must be strings");
    out.push_back(item.string());
  }
  return out;
}

std::optional<std::vector<std::string>> optStringArray(const JsonValue& object, std::string_view key) {
  const auto* value = findField(object, key);
  if (value == nullptr || value->isNull()) return std::nullopt;
  if (!value->isArray()) invalid("\"" + std::string(key) + "\" must be an array");
  std::vector<std::string> out;
  for (const auto& item : value->items()) {
    if (!item.isString()) invalid("\"" + std::string(key) + "\" entries must be strings");
    out.push_back(item.string());
  }
  return out;
}

int requireInt(const JsonValue& object, std::string_view key) {
  const auto& value = requireField(object, key);
  const double number = value.number();
  if (number != static_cast<double>(static_cast<long long>(number))) {
    invalid("\"" + std::string(key) + "\" must be an integer");
  }
  return static_cast<int>(number);
}

std::optional<int> optInt(const JsonValue& object, std::string_view key) {
  const auto* value = findField(object, key);
  if (value == nullptr || value->isNull()) return std::nullopt;
  const double number = value->number();
  if (number != static_cast<double>(static_cast<long long>(number))) {
    invalid("\"" + std::string(key) + "\" must be an integer");
  }
  return static_cast<int>(number);
}

Task parseTask(std::string_view value) {
  if (value == "classification") return Task::Classification;
  if (value == "regression") return Task::Regression;
  invalid("unknown task \"" + std::string(value) + "\"");
}

OutputKind parseKind(std::string_view value) {
  if (value == "probabilities") return OutputKind::Probabilities;
  if (value == "logits") return OutputKind::Logits;
  if (value == "regression") return OutputKind::Regression;
  invalid("unknown output kind \"" + std::string(value) + "\"");
}

Activation parseActivation(std::string_view value) {
  if (value == "identity") return Activation::Identity;
  if (value == "softmax") return Activation::Softmax;
  if (value == "sigmoid") return Activation::Sigmoid;
  invalid("unknown activation \"" + std::string(value) + "\"");
}

CastSpec parseCast(const JsonValue& value) {
  const auto kind = requireString(value, "kind");
  CastSpec cast;
  if (kind == "safe_widen") {
    cast.kind = CastKind::SafeWiden;
  } else if (kind == "float64_to_float32") {
    cast.kind = CastKind::Float64ToFloat32;
    const auto* precision = value.find("precisionLoss");
    if (precision == nullptr || !precision->isString() || precision->string() != "allow") {
      invalid("float64_to_float32 cast requires precisionLoss: \"allow\"");
    }
    cast.precisionLossAllow = true;
  } else {
    invalid("unknown cast kind \"" + kind + "\"");
  }
  return cast;
}

InputBinding parseInput(const JsonValue& value) {
  InputBinding input;
  input.name = requireString(value, "name");
  input.dtype = requireString(value, "dtype");

  const auto& shape = requireField(value, "shape");
  if (!shape.isArray()) invalid("input \"" + input.name + "\": shape must be an array");
  for (const auto& axis : shape.items()) {
    if (axis.isString()) {
      input.shape.push_back(axis.string());
    } else if (axis.isNumber()) {
      input.shape.push_back(axis.numberText());
    } else {
      invalid("input \"" + input.name + "\": shape axis must be a string or number");
    }
  }
  input.columns = requireStringArray(value, "columns");

  if (const auto* cast = findField(value, "cast"); cast != nullptr && !cast->isNull()) {
    input.cast = parseCast(*cast);
  }
  return input;
}

OutputBinding parseOutput(const JsonValue& value, Task task) {
  OutputBinding output;
  output.task = task;
  output.name = requireString(value, "name");
  output.dtype = requireString(value, "dtype");
  output.kind = parseKind(requireString(value, "kind"));
  output.activation = parseActivation(requireString(value, "activation"));
  output.classAxis = optInt(value, "classAxis");

  if (task == Task::Classification) {
    if (const auto* labels = findField(value, "labels"); labels != nullptr && labels->isArray()) {
      for (const auto& label : labels->items()) {
        if (!label.isString()) invalid("output labels must be strings");
        output.labels.push_back(label.string());
      }
    }
    output.positiveClassIndex = optInt(value, "positiveClassIndex");
  }
  validateOutputBinding(output);
  return output;
}

CategoricalFeature parseCategorical(const JsonValue& value) {
  CategoricalFeature feature;
  feature.name = requireString(value, "name");
  feature.source = requireString(value, "source");
  feature.vocab = optString(value, "vocab");
  feature.unknownId = requireInt(value, "unknownId");
  feature.missingId = requireInt(value, "missingId");
  return feature;
}

ContinuousFeature parseContinuous(const JsonValue& value) {
  ContinuousFeature feature;
  feature.name = requireString(value, "name");
  feature.op = requireString(value, "op");
  feature.source = requireStringArray(value, "source");
  return feature;
}

CalendarSpec parseCalendar(const JsonValue& value) {
  CalendarSpec calendar;
  calendar.timezone = requireString(value, "timezone");
  calendar.dateFormat = requireString(value, "dateFormat");
  calendar.timestampUnit = requireString(value, "timestampUnit");
  calendar.weekStartsOn = requireString(value, "weekStartsOn");
  calendar.fiscalYearStartMonth = requireInt(value, "fiscalYearStartMonth");
  calendar.leapDayPolicy = requireString(value, "leapDayPolicy");
  calendar.ambiguousTimePolicy = requireString(value, "ambiguousTimePolicy");
  calendar.nonexistentTimePolicy = requireString(value, "nonexistentTimePolicy");
  return calendar;
}

}  // namespace

TabularSchema parseSchema(std::string_view json, std::string_view what) {
  const auto root = assets::parseJson(json, what);
  if (!root.isObject()) invalid("document must be an object");

  TabularSchema schema;
  schema.task = parseTask(requireString(root, "task"));
  schema.timeColumn = optString(root, "timeColumn");
  schema.sortBy = optStringArray(root, "sortBy").value_or(std::vector<std::string>{});
  schema.rowKey = optString(root, "rowKey");

  if (const auto* calendar = findField(root, "calendar"); calendar != nullptr && !calendar->isNull()) {
    if (!calendar->isObject()) invalid("\"calendar\" must be an object");
    schema.calendar = parseCalendar(*calendar);
  }

  const auto& features = requireField(root, "features");
  if (!features.isObject()) invalid("\"features\" must be an object");
  const auto* continuous = findField(features, "continuous");
  const auto* categorical = findField(features, "categorical");
  if (continuous != nullptr && continuous->isArray()) {
    for (const auto& item : continuous->items()) schema.continuous.push_back(parseContinuous(item));
  }
  if (categorical != nullptr && categorical->isArray()) {
    for (const auto& item : categorical->items()) schema.categorical.push_back(parseCategorical(item));
  }

  const auto& inputs = requireField(root, "inputs");
  if (!inputs.isArray()) invalid("\"inputs\" must be an array");
  for (const auto& item : inputs.items()) schema.inputs.push_back(parseInput(item));

  schema.output = parseOutput(requireField(root, "output"), schema.task);
  return schema;
}

}  // namespace nitro::onnx::tabular::schema
