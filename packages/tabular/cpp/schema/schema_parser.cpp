#include "schema/schema_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <functional>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "TabularErrors.hpp"
#include "assets/json.hpp"
#include "base/date_format.hpp"
#include "schema/dependency_graph.hpp"

namespace nitro::onnx::tabular::schema {

namespace {

using assets::JsonValue;

[[noreturn]] void invalid(const std::string& message) {
  throw TabularException(TabularErrorCode::ConfigInvalid, "schema: " + message);
}

[[noreturn]] void unsupported(const std::string& message) {
  throw TabularException(TabularErrorCode::TransformInvalid, "schema: " + message);
}

[[noreturn]] void dependencyUnsupported(const std::string& message) {
  throw TabularException(TabularErrorCode::FeatureDependencyUnsupported, "schema: " + message);
}

// Rejects every key not in the M1 allow-list. The M2 feature config (transform,
// missing, grouping, window, period, ...) must fail at load instead of being
// silently dropped by a parser that only reads a subset of the fields.
void rejectUnknownKeys(const JsonValue& object, std::vector<std::string_view> allowed,
                       const std::string& what) {
  for (const auto& [key, _] : object.members()) {
    if (std::find(allowed.begin(), allowed.end(), std::string_view(key)) == allowed.end()) {
      invalid("unsupported M1 field \"" + key + "\" in " + what);
    }
  }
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

// One of a small closed set of mode names; the message lists the alternatives.
std::string parseEnumField(const JsonValue& value, const std::string& what,
                           std::initializer_list<std::string_view> allowed) {
  if (!value.isString()) invalid("\"" + what + "\" must be a string");
  const std::string& text = value.string();
  std::string options;
  for (const auto option : allowed) {
    if (text == option) return text;
    if (!options.empty()) options += "|";
    options += std::string(option);
  }
  invalid("\"" + what + "\" must be " + options);
}

std::string requireIdentifier(const JsonValue& object, std::string_view key) {
  std::string value = requireString(object, key);
  if (value.empty()) invalid("\"" + std::string(key) + "\" must not be empty");
  return value;
}

std::vector<std::string> requireStringArray(const JsonValue& object, std::string_view key) {
  const auto& value = requireField(object, key);
  if (!value.isArray()) invalid("\"" + std::string(key) + "\" must be an array");
  std::vector<std::string> out;
  for (const auto& item : value.items()) {
    if (!item.isString()) invalid("\"" + std::string(key) + "\" entries must be strings");
    if (item.string().empty()) invalid("\"" + std::string(key) + "\" entries must not be empty");
    out.push_back(item.string());
  }
  return out;
}

std::optional<std::vector<FeatureRef>> parseFeatureInputs(const JsonValue& value,
                                                          const std::string& featureName) {
  const auto* inputs = findField(value, "inputs");
  if (inputs == nullptr) return std::nullopt;
  if (!inputs->isArray()) invalid("feature \"" + featureName + "\": \"inputs\" must be an array");
  std::vector<FeatureRef> refs;
  for (const auto& item : inputs->items()) {
    if (!item.isObject()) {
      invalid("feature \"" + featureName + "\": \"inputs\" entries must be objects");
    }
    rejectUnknownKeys(item, {"kind", "name"}, "feature input");
    const std::string kind = requireString(item, "kind");
    RefKind refKind;
    if (kind == "column") {
      refKind = RefKind::Column;
    } else if (kind == "feature") {
      refKind = RefKind::Feature;
    } else {
      invalid("feature \"" + featureName + "\": input kind must be \"column\" or \"feature\"");
    }
    refs.push_back({refKind, requireIdentifier(item, "name")});
  }
  return refs;
}

int parseInt(const JsonValue& value, const std::string& what) {
  if (!value.isNumber()) invalid("\"" + what + "\" must be an integer");
  const std::string& text = value.numberText();
  if (text.empty()) invalid("\"" + what + "\" must be an integer");
  std::size_t start = 0;
  if (text[0] == '-') start = 1;
  if (start == text.size()) invalid("\"" + what + "\" must be an integer");
  for (std::size_t j = start; j < text.size(); ++j) {
    if (text[j] < '0' || text[j] > '9') invalid("\"" + what + "\" must be an integer");
  }
  errno = 0;
  char* end = nullptr;
  const long long parsed = std::strtoll(text.c_str(), &end, 10);
  if (errno != 0 || *end != '\0' || parsed < std::numeric_limits<int>::min() ||
      parsed > std::numeric_limits<int>::max()) {
    invalid("\"" + what + "\" is outside the int range");
  }
  return static_cast<int>(parsed);
}

double parseDouble(const JsonValue& value, const std::string& what) {
  if (!value.isNumber()) invalid("\"" + what + "\" must be a number");
  errno = 0;
  char* end = nullptr;
  const double parsed = std::strtod(value.numberText().c_str(), &end);
  if (errno != 0 || *end != '\0') invalid("\"" + what + "\" is not a valid number");
  return parsed;
}

std::optional<int> optInt(const JsonValue& object, std::string_view key) {
  const auto* value = findField(object, key);
  if (value == nullptr || value->isNull()) return std::nullopt;
  return parseInt(*value, std::string(key));
}

std::optional<double> optDouble(const JsonValue& object, std::string_view key) {
  const auto* value = findField(object, key);
  if (value == nullptr || value->isNull()) return std::nullopt;
  return parseDouble(*value, std::string(key));
}

CalendarSpec parseCalendar(const JsonValue& object) {
  rejectUnknownKeys(object,
                    {"timezone", "dateFormat", "timestampUnit", "weekStartsOn",
                     "fiscalYearStartMonth", "leapDayPolicy", "ambiguousTimePolicy",
                     "nonexistentTimePolicy"},
                    "calendar");
  CalendarSpec cal;

  const std::string tz = requireIdentifier(object, "timezone");
  // IANA shape: Area/City (or Etc/...). Reject bare abbreviations and fixed
  // offsets; rule resolution itself belongs to the timezone adapter (§5.6).
  bool tzOk = tz.find('/') != std::string::npos;
  for (const char c : tz) {
    if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '/' || c == '_' ||
          c == '-')) {
      tzOk = false;
    }
  }
  if (!tzOk) {
    invalid("calendar.timezone must be an IANA id (e.g. America/Los_Angeles)");
  }
  cal.timezone = tz;

  cal.dateFormat = requireIdentifier(object, "dateFormat");
  // "ISO" keeps the built-in ISO parser; any other value must compile as a
  // valid dateFormat template (§5.6 dialect).
  if (cal.dateFormat != "ISO" && !base::compileDateFormat(cal.dateFormat)) {
    invalid("calendar.dateFormat is not a valid dateFormat template");
  }

  const std::string tu = requireString(object, "timestampUnit");
  if (tu == "second") {
    cal.timestampUnit = TimestampUnit::Second;
  } else if (tu == "millisecond") {
    cal.timestampUnit = TimestampUnit::Millisecond;
  } else {
    invalid("calendar.timestampUnit must be second|millisecond");
  }

  const std::string ws = requireString(object, "weekStartsOn");
  if (ws == "monday") {
    cal.weekStart = WeekStart::Monday;
  } else if (ws == "sunday") {
    cal.weekStart = WeekStart::Sunday;
  } else {
    invalid("calendar.weekStartsOn must be monday|sunday");
  }

  const auto* fym = findField(object, "fiscalYearStartMonth");
  if (fym == nullptr) invalid("calendar.fiscalYearStartMonth is required");
  const int fiscalMonth = parseInt(*fym, "calendar.fiscalYearStartMonth");
  if (fiscalMonth < 1 || fiscalMonth > 12) {
    invalid("calendar.fiscalYearStartMonth must be 1..12");
  }
  cal.fiscalYearStartMonth = fiscalMonth;

  const std::string lp = requireString(object, "leapDayPolicy");
  if (lp == "previous_day") {
    cal.leapDay = LeapDayPolicy::PreviousDay;
  } else if (lp == "omit") {
    cal.leapDay = LeapDayPolicy::Omit;
  } else {
    invalid("calendar.leapDayPolicy must be previous_day|omit");
  }

  if (requireString(object, "ambiguousTimePolicy") != "reject") {
    invalid("calendar.ambiguousTimePolicy must be reject in this slice");
  }
  if (requireString(object, "nonexistentTimePolicy") != "reject") {
    invalid("calendar.nonexistentTimePolicy must be reject in this slice");
  }
  return cal;
}

Task parseTask(std::string_view value) {
  if (value == "classification") return Task::Classification;
  if (value == "regression") return Task::Regression;
  if (value == "forecasting") return Task::Forecasting;
  invalid("unknown task \"" + std::string(value) + "\"");
}

bool taskMatches(std::string_view declared, Task task) {
  return (declared == "classification" && task == Task::Classification) ||
         (declared == "regression" && task == Task::Regression) ||
         (declared == "forecasting" && task == Task::Forecasting);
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

InputBinding parseInput(const JsonValue& value) {
  if (findField(value, "cast") != nullptr) {
    unsupported("input cast is not supported in M1");
  }
  rejectUnknownKeys(value, {"name", "dtype", "shape", "columns", "scale", "zeroPoint"},
                    "input binding");
  InputBinding input;
  input.name = requireIdentifier(value, "name");
  input.dtype = requireString(value, "dtype");
  if (auto s = optDouble(value, "scale")) input.scale = *s;
  if (auto z = optDouble(value, "zeroPoint")) input.zeroPoint = *z;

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
  return input;
}

OutputBinding parseOutput(const JsonValue& value, Task task) {
  rejectUnknownKeys(value,
                    {"task", "name", "dtype", "kind", "activation", "classAxis", "labels",
                     "positiveClassIndex", "scale", "zeroPoint"},
                    "output binding");

  if (const auto* declared = findField(value, "task"); declared != nullptr) {
    if (!declared->isString()) invalid("output \"task\" must be a string");
    if (!taskMatches(declared->string(), task)) {
      invalid("output task does not match the schema task");
    }
  }

  OutputBinding output;
  output.task = task;
  output.name = requireString(value, "name");
  output.dtype = requireString(value, "dtype");
  if (auto s = optDouble(value, "scale")) output.scale = *s;
  if (auto z = optDouble(value, "zeroPoint")) output.zeroPoint = *z;
  output.kind = parseKind(requireString(value, "kind"));
  output.activation = parseActivation(requireString(value, "activation"));

  // M1 resolves the class axis as the last axis (1); a declared classAxis must
  // agree with that.
  if (const auto* axis = findField(value, "classAxis"); axis != nullptr) {
    const int axisValue = parseInt(*axis, "classAxis");
    if (axisValue != 1) invalid("output classAxis must be 1 in M1");
    output.classAxis = axisValue;
  }

  if (const auto* labels = findField(value, "labels"); labels != nullptr) {
    if (!labels->isArray()) invalid("output \"labels\" must be an array");
    for (const auto& label : labels->items()) {
      if (!label.isString()) invalid("output labels must be strings");
      output.labels.push_back(label.string());
    }
  }

  if (task == Task::Classification) {
    output.positiveClassIndex = optInt(value, "positiveClassIndex");
  } else {
    // Regression / forecasting carry no classification-only field.
    if (findField(value, "labels") != nullptr) invalid("non-classification output must not declare labels");
    if (findField(value, "classAxis") != nullptr) invalid("non-classification output must not declare classAxis");
    if (findField(value, "positiveClassIndex") != nullptr) {
      invalid("non-classification output must not declare positiveClassIndex");
    }
  }

  validateOutputBinding(output);
  return output;
}

std::optional<DenominatorPolicy> parseDenominator(const JsonValue& value, const std::string& featureName) {
  const auto* d = findField(value, "denominator");
  if (d == nullptr) return std::nullopt;
  if (!d->isObject()) invalid("feature \"" + featureName + "\": denominator must be an object");
  rejectUnknownKeys(*d, {"zero", "negative"}, "denominator");

  DenominatorPolicy policy;
  if (const auto* z = findField(*d, "zero"); z != nullptr) {
    if (!z->isString()) invalid("feature \"" + featureName + "\": denominator.zero must be a string");
    if (z->string() == "reject") {
      policy.zero = DenomZero::Reject;
    } else if (z->string() == "missing") {
      policy.zero = DenomZero::Missing;
    } else {
      invalid("feature \"" + featureName + "\": denominator.zero must be reject|missing");
    }
  }
  if (const auto* n = findField(*d, "negative"); n != nullptr) {
    if (!n->isString()) invalid("feature \"" + featureName + "\": denominator.negative must be a string");
    if (n->string() == "reject") {
      policy.negative = DenomNegative::Reject;
    } else if (n->string() == "allow") {
      policy.negative = DenomNegative::Allow;
    } else {
      invalid("feature \"" + featureName + "\": denominator.negative must be reject|allow");
    }
  }
  return policy;
}

GroupingSpec parseGrouping(const JsonValue& value, const std::string& featureName) {
  const auto* g = findField(value, "grouping");
  if (g == nullptr) {
    invalid("feature \"" + featureName + "\": grouping spec is required");
  }
  if (!g->isObject()) invalid("feature \"" + featureName + "\": grouping must be an object");
  rejectUnknownKeys(*g, {"groupBy", "missingGroupPolicy"}, "grouping");

  GroupingSpec spec;
  if (const auto* gb = findField(*g, "groupBy")) {
    if (!gb->isArray()) invalid("feature \"" + featureName + "\": grouping.groupBy must be an array");
    std::vector<std::string> cols;
    for (const auto& item : gb->items()) {
      if (!item.isString()) invalid("grouping.groupBy entries must be strings");
      if (item.string().empty()) invalid("grouping.groupBy entries must not be empty");
      cols.push_back(item.string());
    }
    spec.groupBy = std::move(cols);
  }
  const auto* mp = findField(*g, "missingGroupPolicy");
  if (mp == nullptr || !mp->isString()) {
    invalid("feature \"" + featureName + "\": grouping.missingGroupPolicy is required");
  }
  const std::string policy = mp->string();
  if (policy != "reject" && policy != "missing") {
    invalid("feature \"" + featureName + "\": missingGroupPolicy must be reject|missing");
  }
  spec.missingGroupPolicy = policy;
  return spec;
}

TimeComponent parseTimeComponent(const JsonValue& value, const std::string& featureName) {
  const std::string comp = requireString(value, "component");
  if (comp == "year") return TimeComponent::Year;
  if (comp == "month") return TimeComponent::Month;
  if (comp == "quarter") return TimeComponent::Quarter;
  if (comp == "week") return TimeComponent::Week;
  if (comp == "weekday") return TimeComponent::Weekday;
  if (comp == "day_of_month") return TimeComponent::DayOfMonth;
  if (comp == "day_of_year") return TimeComponent::DayOfYear;
  if (comp == "days_since") return TimeComponent::DaysSince;
  invalid("feature \"" + featureName + "\": unknown time_component \"" + comp + "\"");
}

ShareAggregate parseShareAggregate(const JsonValue& value, const std::string& featureName) {
  const std::string agg = requireString(value, "denominatorAggregate");
  if (agg == "sum") return ShareAggregate::Sum;
  if (agg == "mean") return ShareAggregate::Mean;
  if (agg == "max") return ShareAggregate::Max;
  if (agg == "min") return ShareAggregate::Min;
  invalid("feature \"" + featureName + "\": denominatorAggregate must be sum|mean|max|min");
}

ShareScope parseShareScope(const JsonValue& value, const std::string& featureName) {
  const std::string scope = requireString(value, "scope");
  if (scope == "batch") return ShareScope::Batch;
  if (scope == "prefix") return ShareScope::Prefix;
  if (scope == "history_and_self") return ShareScope::HistoryAndSelf;
  invalid("feature \"" + featureName + "\": scope must be batch|prefix|history_and_self");
}

AggregateMissing parseAggregateMissing(const JsonValue& value, const std::string& featureName) {
  const auto* field = findField(value, "aggregateMissing");
  if (field == nullptr || !field->isString()) {
    invalid("feature \"" + featureName + "\": aggregateMissing must be skip|propagate");
  }
  const std::string policy = field->string();
  if (policy == "skip") return AggregateMissing::Skip;
  if (policy == "propagate") return AggregateMissing::Propagate;
  invalid("feature \"" + featureName + "\": aggregateMissing must be skip|propagate");
}

WindowSpec parseWindowSpec(const JsonValue& value, const std::string& featureName) {
  const auto* w = findField(value, "window");
  if (w == nullptr) invalid("feature \"" + featureName + "\": window spec is required");
  if (!w->isObject()) invalid("feature \"" + featureName + "\": window must be an object");

  const std::string kind = requireString(*w, "kind");
  WindowSpec spec;
  if (kind == "rows") {
    spec.kind = WindowKind::Rows;
    rejectUnknownKeys(*w, {"kind", "size", "includeCurrent", "minPeriods", "insufficient"}, "window");
    spec.size = parseInt(requireField(*w, "size"), "window.size");
    if (spec.size <= 0) invalid("feature \"" + featureName + "\": window.size must be a positive integer");
    spec.minPeriods = parseInt(requireField(*w, "minPeriods"), "window.minPeriods");
    if (spec.minPeriods <= 0) invalid("feature \"" + featureName + "\": window.minPeriods must be positive");
    if (spec.minPeriods > spec.size) {
      invalid("feature \"" + featureName + "\": window.minPeriods must not exceed size");
    }
    const auto* inc = findField(*w, "includeCurrent");
    if (inc != nullptr) {
      if (!inc->isBool()) invalid("feature \"" + featureName + "\": window.includeCurrent must be a boolean");
      spec.includeCurrent = inc->boolean();
    }
    const auto* ins = findField(*w, "insufficient");
    if (ins != nullptr) {
      const std::string policy = requireString(*w, "insufficient");
      if (policy == "missing") spec.insufficient = InsufficientPolicy::Missing;
      else if (policy == "reject") spec.insufficient = InsufficientPolicy::Reject;
      else invalid("feature \"" + featureName + "\": window.insufficient must be missing|reject");
    }
  } else if (kind == "duration") {
    spec.kind = WindowKind::Duration;
    rejectUnknownKeys(*w, {"kind", "value", "unit", "direction", "closed", "includeCurrent",
                          "minPeriods", "insufficient"},
                     "window");
    spec.value = parseDouble(requireField(*w, "value"), "window.value");
    if (!std::isfinite(spec.value) || spec.value <= 0.0) {
      invalid("feature \"" + featureName + "\": window.value must be a positive finite number");
    }
    const std::string unit = requireString(*w, "unit");
    if (unit != "day" && unit != "week" && unit != "month" && unit != "year") {
      invalid("feature \"" + featureName + "\": window.unit must be day|week|month|year");
    }
    spec.unit = unit;
    const auto* dir = findField(*w, "direction");
    if (dir != nullptr && (!dir->isString() || dir->string() != "trailing")) {
      invalid("feature \"" + featureName + "\": duration window direction is trailing only in P0");
    }
    const auto* cl = findField(*w, "closed");
    spec.closed = cl != nullptr ? cl->string() : "both";
    if (spec.closed != "right" && spec.closed != "left" && spec.closed != "both") {
      invalid("feature \"" + featureName + "\": window.closed must be right|left|both");
    }
    spec.minPeriods = parseInt(requireField(*w, "minPeriods"), "window.minPeriods");
    if (spec.minPeriods <= 0) invalid("feature \"" + featureName + "\": window.minPeriods must be positive");
    const auto* inc = findField(*w, "includeCurrent");
    if (inc != nullptr) {
      if (!inc->isBool()) invalid("feature \"" + featureName + "\": window.includeCurrent must be a boolean");
      spec.includeCurrent = inc->boolean();
    }
    const auto* ins = findField(*w, "insufficient");
    if (ins != nullptr) {
      const std::string policy = requireString(*w, "insufficient");
      if (policy == "missing") spec.insufficient = InsufficientPolicy::Missing;
      else if (policy == "reject") spec.insufficient = InsufficientPolicy::Reject;
      else invalid("feature \"" + featureName + "\": window.insufficient must be missing|reject");
    }
  } else {
    invalid("feature \"" + featureName + "\": window.kind must be rows|duration");
  }
  return spec;
}

MatchSpec parseMatchSpec(const JsonValue& value, const std::string& featureName) {
  const auto* m = findField(value, "match");
  if (m == nullptr) invalid("feature \"" + featureName + "\": match spec is required");
  if (!m->isObject()) invalid("feature \"" + featureName + "\": match must be an object");
  rejectUnknownKeys(*m, {"grouping", "aggregate", "onMultiple"}, "match");

  MatchSpec spec;
  const auto* g = findField(*m, "grouping");
  if (g == nullptr) invalid("feature \"" + featureName + "\": match.grouping is required");
  if (!g->isObject()) invalid("feature \"" + featureName + "\": match.grouping must be an object");
  rejectUnknownKeys(*g, {"groupBy", "missingGroupPolicy"}, "match.grouping");
  if (const auto* gb = findField(*g, "groupBy")) {
    if (!gb->isArray()) invalid("feature \"" + featureName + "\": match.grouping.groupBy must be an array");
    std::vector<std::string> cols;
    for (const auto& item : gb->items()) {
      if (!item.isString()) invalid("match.grouping.groupBy entries must be strings");
      if (item.string().empty()) invalid("match.grouping.groupBy entries must not be empty");
      cols.push_back(item.string());
    }
    spec.grouping.groupBy = std::move(cols);
  }
  const auto* mp = findField(*g, "missingGroupPolicy");
  if (mp == nullptr || !mp->isString()) {
    invalid("feature \"" + featureName + "\": match.grouping.missingGroupPolicy is required");
  }
  const std::string policy = mp->string();
  if (policy != "reject" && policy != "missing") {
    invalid("feature \"" + featureName + "\": missingGroupPolicy must be reject|missing");
  }
  spec.grouping.missingGroupPolicy = policy;

  const std::string agg = requireString(*m, "aggregate");
  if (agg == "sum") spec.aggregate = PeriodAggregate::Sum;
  else if (agg == "mean") spec.aggregate = PeriodAggregate::Mean;
  else if (agg == "max") spec.aggregate = PeriodAggregate::Max;
  else if (agg == "min") spec.aggregate = PeriodAggregate::Min;
  else invalid("feature \"" + featureName + "\": match.aggregate must be sum|mean|max|min");

  const std::string on = requireString(*m, "onMultiple");
  if (on != "aggregate" && on != "reject") {
    invalid("feature \"" + featureName + "\": match.onMultiple must be aggregate|reject");
  }
  spec.onMultiple = on;
  return spec;
}

PeriodAlignment parseAlignment(const JsonValue& value, const std::string& featureName) {
  const auto* a = findField(value, "alignment");
  if (a == nullptr) invalid("feature \"" + featureName + "\": alignment spec is required");
  if (!a->isObject()) invalid("feature \"" + featureName + "\": alignment must be an object");
  const std::string kind = requireString(*a, "alignment");
  PeriodAlignment spec;
  if (kind == "calendar_period") {
    spec.kind = AlignmentKind::CalendarPeriod;
  } else if (kind == "nearest") {
    spec.kind = AlignmentKind::Nearest;
    rejectUnknownKeys(*a, {"alignment", "nearestWithin"}, "alignment");
    const auto* w = findField(*a, "nearestWithin");
    if (w == nullptr || !w->isObject()) {
      invalid("feature \"" + featureName + "\": nearest alignment requires nearestWithin");
    }
    rejectUnknownKeys(*w, {"value", "unit"}, "alignment.nearestWithin");
    const auto* v = findField(*w, "value");
    const auto* u = findField(*w, "unit");
    if (v == nullptr || !v->isNumber()) invalid("feature \"" + featureName + "\": nearestWithin.value must be a number");
    if (u == nullptr || !u->isString()) invalid("feature \"" + featureName + "\": nearestWithin.unit must be a string");
    spec.nearestValue = parseDouble(*v, "nearestWithin.value");
    spec.nearestUnit = u->string();
    if (spec.nearestValue < 0) invalid("feature \"" + featureName + "\": nearestWithin.value must be non-negative");
    if (spec.nearestUnit != "day" && spec.nearestUnit != "week" && spec.nearestUnit != "month" &&
        spec.nearestUnit != "year") {
      invalid("feature \"" + featureName + "\": nearestWithin.unit must be day|week|month|year");
    }
  } else if (kind == "same_calendar_position") {
    spec.kind = AlignmentKind::SameCalendarPosition;
  } else {
    invalid("feature \"" + featureName + "\": alignment must be calendar_period|same_calendar_position|nearest");
  }
  return spec;
}

std::optional<MissingSpec> parseMissing(const JsonValue& value, const std::string& featureName) {
  const auto* m = findField(value, "missing");
  if (m == nullptr) return std::nullopt;
  if (!m->isObject()) invalid("feature \"" + featureName + "\": missing must be an object");
  rejectUnknownKeys(*m, {"kind", "value", "trainingMean"}, "missing");

  const std::string kind = requireString(*m, "kind");
  MissingSpec spec;
  if (kind == "fixed") {
    spec.kind = MissingKind::Fixed;
    const auto* v = findField(*m, "value");
    if (v == nullptr) invalid("feature \"" + featureName + "\": missing.kind fixed requires a value");
    spec.value = parseDouble(*v, "missing.value");
  } else if (kind == "mean") {
    spec.kind = MissingKind::Mean;
    const auto* t = findField(*m, "trainingMean");
    if (t == nullptr) invalid("feature \"" + featureName + "\": missing.kind mean requires trainingMean");
    spec.trainingMean = parseDouble(*t, "missing.trainingMean");
  } else {
    invalid("feature \"" + featureName + "\": missing.kind must be fixed|mean");
  }
  return spec;
}

std::vector<TransformSpec> parseTransforms(const JsonValue& value, const std::string& featureName) {
  const auto* t = findField(value, "transform");
  if (t == nullptr) return {};
  if (!t->isArray()) invalid("feature \"" + featureName + "\": transform must be an array");

  std::vector<TransformSpec> out;
  for (const auto& entry : t->items()) {
    if (!entry.isObject()) invalid("feature \"" + featureName + "\": transform entry must be an object");
    const std::string kind = requireString(entry, "kind");
    TransformSpec spec;

    if (kind == "log1p") {
      spec.kind = TransformKind::Log1p;
      rejectUnknownKeys(entry, {"kind", "onInvalid"}, "transform");
      const auto* oi = findField(entry, "onInvalid");
      if (oi != nullptr) {
        if (!oi->isString()) invalid("feature \"" + featureName + "\": log1p.onInvalid must be a string");
        if (oi->string() == "reject") {
          spec.onInvalid = InvalidPolicy::Reject;
        } else if (oi->string() == "missing") {
          spec.onInvalid = InvalidPolicy::Missing;
        } else {
          invalid("feature \"" + featureName + "\": log1p.onInvalid must be reject|missing");
        }
      }
    } else if (kind == "clip") {
      spec.kind = TransformKind::Clip;
      rejectUnknownKeys(entry, {"kind", "min", "max"}, "transform");
      spec.min = parseDouble(requireField(entry, "min"), "transform.min");
      spec.max = parseDouble(requireField(entry, "max"), "transform.max");
      if (spec.min > spec.max) invalid("feature \"" + featureName + "\": clip min must not exceed max");
    } else if (kind == "standard") {
      spec.kind = TransformKind::Standard;
      rejectUnknownKeys(entry, {"kind", "mean", "std"}, "transform");
      spec.mean = parseDouble(requireField(entry, "mean"), "transform.mean");
      spec.std = parseDouble(requireField(entry, "std"), "transform.std");
      if (spec.std == 0.0) invalid("feature \"" + featureName + "\": standard std must not be zero");
    } else if (kind == "minmax") {
      spec.kind = TransformKind::MinMax;
      rejectUnknownKeys(entry, {"kind", "min", "max"}, "transform");
      spec.min = parseDouble(requireField(entry, "min"), "transform.min");
      spec.max = parseDouble(requireField(entry, "max"), "transform.max");
      if (spec.max == spec.min) invalid("feature \"" + featureName + "\": minmax max must differ from min");
    } else {
      invalid("feature \"" + featureName + "\": unknown transform kind \"" + kind + "\"");
    }
    out.push_back(spec);
  }
  return out;
}

ContinuousFeature parseContinuous(const JsonValue& value) {
  const std::string op = requireString(value, "op");
  std::vector<std::string_view> allowed;
  if (op == "time_component") {
    allowed = {"name", "op", "source", "inputs", "component", "baseDate", "missing", "transform"};
  } else if (op == "share") {
    allowed = {"name", "op", "source", "inputs", "grouping", "denominatorAggregate", "scope",
               "aggregateMissing", "denominator", "missing", "transform"};
  } else if (op == "rolling_mean" || op == "rolling_min" || op == "rolling_max") {
    allowed = {"name", "op", "source", "inputs", "grouping", "window"};
  } else if (op == "rolling_std" || op == "rolling_variance") {
    allowed = {"name", "op", "source", "inputs", "grouping", "window", "varianceMode"};
  } else if (op == "trend_slope") {
    allowed = {"name", "op", "source", "inputs", "grouping", "window", "slopeAxis", "timeUnit"};
  } else if (op == "cumsum") {
    allowed = {"name", "op", "source", "inputs", "grouping", "reset", "includeCurrent",
               "missingBehavior", "missing"};
  } else if (op == "yoy" || op == "mom") {
    allowed = {"name", "op", "source", "inputs", "period", "alignment", "match",
               "missingPeriod", "aggregateMissing", "denominator"};
  } else if (op == "lag") {
    allowed = {"name", "op", "source", "inputs", "lagSteps", "grouping", "missing", "transform"};
  } else {
    allowed = {"name", "op", "source", "inputs", "denominator", "missing", "transform"};
  }
  rejectUnknownKeys(value, allowed, "continuous feature");

  ContinuousFeature feature;
  feature.name = requireIdentifier(value, "name");
  feature.op = op;

  const bool hasSource = findField(value, "source") != nullptr;
  const bool hasInputs = findField(value, "inputs") != nullptr;
  if (hasSource && hasInputs) {
    invalid("feature \"" + feature.name + "\" must use either \"source\" or \"inputs\", not both");
  }
  if (!hasSource && !hasInputs) {
    invalid("feature \"" + feature.name + "\" must declare \"source\" or \"inputs\"");
  }
  if (hasSource) feature.source = requireStringArray(value, "source");
  feature.inputs = parseFeatureInputs(value, feature.name);

  const size_t depCount = feature.inputs ? feature.inputs->size() : feature.source.size();

  if (feature.op == "raw") {
    // Direct read, no alias layer: a raw feature binds to exactly one dependency
    // and its name must equal that column (no alias layer).
    if (depCount != 1) {
      invalid("raw continuous feature \"" + feature.name + "\" must declare exactly one dependency");
    }
    const std::string& only = feature.inputs ? (*feature.inputs)[0].name : feature.source[0];
    if (feature.name != only) {
      invalid("raw continuous feature \"" + feature.name + "\" must name its source \"" + only +
              "\" (alias is not supported)");
    }
  } else if (feature.op == "difference") {
    if (depCount != 2) {
      invalid("difference feature \"" + feature.name + "\" must declare [left, right]");
    }
    if (findField(value, "denominator") != nullptr) {
      invalid("difference feature \"" + feature.name + "\" must not declare a denominator policy");
    }
  } else if (feature.op == "ratio" || feature.op == "unit_price") {
    if (depCount != 2) {
      invalid(feature.op + " feature \"" + feature.name + "\" must declare two dependencies");
    }
    feature.denominator = parseDenominator(value, feature.name);
  } else if (feature.op == "time_component") {
    if (depCount != 1) {
      invalid("time_component feature \"" + feature.name + "\" must declare exactly one date column");
    }
    feature.timeComponent = parseTimeComponent(value, feature.name);
    if (const auto* base = findField(value, "baseDate")) {
      if (!base->isString() || base->string().empty()) {
        invalid("feature \"" + feature.name + "\": baseDate must be a non-empty ISO date");
      }
      feature.baseDate = base->string();
    }
    if (*feature.timeComponent == TimeComponent::DaysSince && !feature.baseDate) {
      invalid("feature \"" + feature.name + "\": days_since requires a baseDate");
    }
  } else if (feature.op == "share") {
    if (depCount != 1) {
      invalid("share feature \"" + feature.name + "\" must declare exactly one numerator column");
    }
    feature.grouping = parseGrouping(value, feature.name);
    feature.denominatorAggregate = parseShareAggregate(value, feature.name);
    feature.scope = parseShareScope(value, feature.name);
    feature.aggregateMissing = parseAggregateMissing(value, feature.name);
    feature.denominator = parseDenominator(value, feature.name);
  } else if (feature.op == "rolling_mean" || feature.op == "rolling_min" ||
             feature.op == "rolling_max" || feature.op == "rolling_std" ||
             feature.op == "rolling_variance") {
    if (depCount != 1) {
      invalid("rolling feature \"" + feature.name + "\" must declare exactly one source column");
    }
    feature.grouping = parseGrouping(value, feature.name);
    feature.window = parseWindowSpec(value, feature.name);
    if (feature.op == "rolling_std" || feature.op == "rolling_variance") {
      const auto* vm = findField(value, "varianceMode");
      if (vm == nullptr) invalid("feature \"" + feature.name + "\": varianceMode is required");
      const std::string mode = requireString(value, "varianceMode");
      if (mode == "population") feature.varianceMode = VarianceMode::Population;
      else if (mode == "sample") feature.varianceMode = VarianceMode::Sample;
      else invalid("feature \"" + feature.name + "\": varianceMode must be population|sample");
    }
  } else if (feature.op == "trend_slope") {
    if (depCount != 1) {
      invalid("trend_slope feature \"" + feature.name + "\" must declare exactly one source column");
    }
    feature.grouping = parseGrouping(value, feature.name);
    feature.window = parseWindowSpec(value, feature.name);
    const std::string axis = requireString(value, "slopeAxis");
    if (axis == "index") {
      feature.slopeAxis = SlopeAxis::Index;
    } else if (axis == "time") {
      feature.slopeAxis = SlopeAxis::Time;
      const auto* tu = findField(value, "timeUnit");
      if (tu == nullptr || !tu->isString()) {
        invalid("trend_slope time axis \"" + feature.name + "\" requires a timeUnit");
      }
      const std::string unit = tu->string();
      if (unit == "day" || unit == "week" || unit == "month" || unit == "year") {
        feature.timeUnit = unit;
      } else {
        invalid("trend_slope \"" + feature.name + "\": timeUnit must be day|week|month|year");
      }
    } else {
      invalid("feature \"" + feature.name + "\": slopeAxis must be index|time");
    }
  } else if (feature.op == "cumsum") {
    if (depCount != 1) {
      invalid("cumsum feature \"" + feature.name + "\" must declare exactly one source column");
    }
    feature.grouping = parseGrouping(value, feature.name);
    const auto* reset = findField(value, "reset");
    if (reset == nullptr) invalid("feature \"" + feature.name + "\": reset spec is required");
    if (!reset->isObject()) invalid("feature \"" + feature.name + "\": reset must be an object");
    rejectUnknownKeys(*reset, {"period"}, "reset");
    const std::string period = requireString(*reset, "period");
    if (period == "none") {
      feature.resetPeriod = ResetPeriod::None;
    } else if (period == "day") {
      feature.resetPeriod = ResetPeriod::Day;
    } else if (period == "month") {
      feature.resetPeriod = ResetPeriod::Month;
    } else if (period == "quarter") {
      feature.resetPeriod = ResetPeriod::Quarter;
    } else if (period == "year") {
      feature.resetPeriod = ResetPeriod::Year;
    } else if (period == "week") {
      feature.resetPeriod = ResetPeriod::Week;
    } else if (period == "fiscal_year") {
      feature.resetPeriod = ResetPeriod::FiscalYear;
    } else {
      invalid("feature \"" + feature.name + "\": reset.period must be none|day|week|month|quarter|year|fiscal_year");
    }
    const auto* inc = findField(value, "includeCurrent");
    if (inc == nullptr || !inc->isBool()) {
      invalid("feature \"" + feature.name + "\": includeCurrent must be a boolean");
    }
    feature.includeCurrent = inc->boolean();
    const auto* mb = findField(value, "missingBehavior");
    if (mb == nullptr || !mb->isString()) {
      invalid("feature \"" + feature.name + "\": missingBehavior is required");
    }
    const std::string behavior = mb->string();
    if (behavior == "skip_continue") feature.missingBehavior = MissingBehavior::SkipContinue;
    else if (behavior == "propagate_missing") feature.missingBehavior = MissingBehavior::PropagateMissing;
    else invalid("feature \"" + feature.name + "\": missingBehavior must be skip_continue|propagate_missing");
  } else if (feature.op == "lag") {
    if (depCount != 1) {
      invalid("lag feature \"" + feature.name + "\" must declare exactly one source column");
    }
    feature.lagSteps = 1;
    if (const auto* steps = findField(value, "lagSteps")) {
      if (!steps->isNumber()) invalid("feature \"" + feature.name + "\": lagSteps must be a number");
      feature.lagSteps = parseInt(*steps, "lagSteps");
      if (feature.lagSteps < 1) {
        invalid("feature \"" + feature.name + "\": lagSteps must be >= 1");
      }
    }
    if (findField(value, "grouping") != nullptr) {
      feature.grouping = parseGrouping(value, feature.name);
    }
  } else if (feature.op == "yoy" || feature.op == "mom") {
    if (depCount != 1) {
      invalid(feature.op + " feature \"" + feature.name + "\" must declare exactly one source column");
    }
    const std::string period = requireString(value, "period");
    if (feature.op == "yoy" && period != "year") {
      invalid("yoy feature \"" + feature.name + "\" period must be \"year\"");
    }
    if (feature.op == "mom" && period != "month") {
      invalid("mom feature \"" + feature.name + "\" period must be \"month\"");
    }
    feature.period = feature.op == "yoy" ? PeriodKind::Year : PeriodKind::Month;
    feature.alignment = parseAlignment(value, feature.name);
    feature.match = parseMatchSpec(value, feature.name);
    const auto* mp = findField(value, "missingPeriod");
    if (mp == nullptr || !mp->isString()) {
      invalid("feature \"" + feature.name + "\": missingPeriod is required");
    }
    const std::string missing = mp->string();
    if (missing == "missing") feature.missingPeriod = MissingPeriod::Missing;
    else if (missing == "reject") feature.missingPeriod = MissingPeriod::Reject;
    else invalid("feature \"" + feature.name + "\": missingPeriod must be missing|reject");
    feature.aggregateMissing = AggregateMissing::Skip;
    if (findField(value, "aggregateMissing") != nullptr) {
      feature.aggregateMissing = parseAggregateMissing(value, feature.name);
    }
    feature.denominator = parseDenominator(value, feature.name);
  } else {
    unsupported("continuous operator \"" + feature.op + "\" is not supported in this slice");
  }

  feature.missing = parseMissing(value, feature.name);
  feature.transform = parseTransforms(value, feature.name);
  if (feature.op == "cumsum" && !feature.missing) {
    invalid("feature \"" + feature.name + "\": cumsum requires a missing spec");
  }
  return feature;
}

CategoricalFeature parseCategorical(const JsonValue& value) {
  rejectUnknownKeys(value, {"name", "source", "vocab", "unknownId", "missingId"},
                    "categorical feature");
  CategoricalFeature feature;
  feature.name = requireIdentifier(value, "name");
  feature.source = requireIdentifier(value, "source");

  const auto* vocab = findField(value, "vocab");
  if (vocab == nullptr) {
    invalid("categorical feature \"" + feature.name + "\" requires a vocab asset");
  }
  if (!vocab->isString() || vocab->string().empty()) {
    invalid("categorical feature \"" + feature.name + "\": vocab must be a non-empty path");
  }
  feature.vocab = vocab->string();

  const auto unknown = findField(value, "unknownId");
  const auto missing = findField(value, "missingId");
  if (unknown == nullptr || missing == nullptr) {
    invalid("categorical feature \"" + feature.name + "\" requires unknownId and missingId");
  }
  feature.unknownId = parseInt(*unknown, "unknownId");
  feature.missingId = parseInt(*missing, "missingId");
  if (feature.unknownId == feature.missingId) {
    invalid("categorical feature \"" + feature.name + "\": unknownId must differ from missingId");
  }
  return feature;
}

}  // namespace

TabularSchema parseSchema(std::string_view json, std::string_view what) {
  const auto root = assets::parseJson(json, what);
  if (!root.isObject()) invalid("document must be an object");

  rejectUnknownKeys(root, {"task", "features", "inputs", "output", "timeColumn", "sortBy",
                           "rowKey", "calendar", "windowLength", "horizon", "stride", "target",
                           "windowing", "inputLayout", "multiStep", "sequenceColumn",
                           "knownFutureColumns", "feedbackColumn", "stepAggregation"},
                    "schema root");

  TabularSchema schema;
  schema.task = parseTask(requireString(root, "task"));

  // Forecasting sliding-window parameters (§16.4). Required for forecasting;
  // rejected on other tasks. Values are positive integers; stride defaults to 1.
  int horizonValue = 0;
  if (schema.task == Task::Forecasting) {
    schema.windowLength = parseInt(requireField(root, "windowLength"), "windowLength");
    horizonValue = parseInt(requireField(root, "horizon"), "horizon");
    if (schema.windowLength < 1) invalid("windowLength must be >= 1");
    if (horizonValue < 1) invalid("horizon must be >= 1");
    if (const auto* st = findField(root, "stride")) {
      schema.stride = parseInt(*st, "stride");
      if (schema.stride < 1) invalid("stride must be >= 1");
    }
    if (const auto* tgt = findField(root, "target")) {
      if (!tgt->isString() || tgt->string().empty()) invalid("target must be a non-empty column name");
      schema.target = tgt->string();
    }

    // §16.4.2-§16.4.6 windowing / layout / multi-step / grouping modes.
    if (const auto* w = findField(root, "windowing")) {
      const std::string mode = parseEnumField(*w, "windowing", {"engine", "passthrough"});
      schema.windowing = mode == "passthrough" ? TabularSchema::Windowing::Passthrough
                                               : TabularSchema::Windowing::Engine;
    }
    if (const auto* layout = findField(root, "inputLayout")) {
      const std::string mode =
          parseEnumField(*layout, "inputLayout", {"sequence", "flattened", "perStep"});
      if (mode == "flattened") {
        schema.inputLayout = TabularSchema::InputLayout::Flattened;
      } else if (mode == "perStep") {
        schema.inputLayout = TabularSchema::InputLayout::PerStep;
      } else {
        schema.inputLayout = TabularSchema::InputLayout::Sequence;
      }
    }
    if (const auto* agg = findField(root, "stepAggregation")) {
      const std::string mode =
          parseEnumField(*agg, "stepAggregation", {"last", "mean", "sum", "max"});
      if (schema.inputLayout != TabularSchema::InputLayout::PerStep) {
        invalid("stepAggregation is only valid with inputLayout perStep");
      }
      if (mode == "mean") {
        schema.stepAggregation = TabularSchema::StepAggregation::Mean;
      } else if (mode == "sum") {
        schema.stepAggregation = TabularSchema::StepAggregation::Sum;
      } else if (mode == "max") {
        schema.stepAggregation = TabularSchema::StepAggregation::Max;
      } else {
        schema.stepAggregation = TabularSchema::StepAggregation::Last;
      }
    }
    if (const auto* step = findField(root, "multiStep")) {
      const std::string mode = parseEnumField(*step, "multiStep", {"direct", "recursive"});
      schema.multiStep = mode == "recursive" ? TabularSchema::MultiStep::Recursive
                                             : TabularSchema::MultiStep::Direct;
    }
    if (const auto* seq = findField(root, "sequenceColumn")) {
      if (!seq->isString() || seq->string().empty()) {
        invalid("sequenceColumn must be a non-empty column name");
      }
      schema.sequenceColumn = seq->string();
    }
    if (const auto* known = findField(root, "knownFutureColumns")) {
      if (!known->isArray()) invalid("knownFutureColumns must be an array");
      for (const auto& item : known->items()) {
        if (!item.isString() || item.string().empty()) {
          invalid("knownFutureColumns entries must be non-empty strings");
        }
        schema.knownFutureColumns.push_back(item.string());
      }
    }
    if (const auto* feedback = findField(root, "feedbackColumn")) {
      if (!feedback->isString() || feedback->string().empty()) {
        invalid("feedbackColumn must be a non-empty column name");
      }
      schema.feedbackColumn = feedback->string();
    }
    // Passthrough has no overlap by definition: the caller already laid the rows
    // out as blocks of `windowLength`, so a stride other than 1 is ambiguous.
    if (schema.windowing == TabularSchema::Windowing::Passthrough && schema.stride != 1) {
      invalid("windowing passthrough requires stride 1");
    }
    // Recursive re-derives one step at a time: it needs an explicit feedback
    // column, and a passthrough layout cannot slide the window it advances.
    if (schema.multiStep == TabularSchema::MultiStep::Recursive) {
      if (!schema.feedbackColumn) {
        invalid("multiStep recursive requires a feedbackColumn");
      }
      if (schema.windowing == TabularSchema::Windowing::Passthrough) {
        invalid("multiStep recursive does not support windowing passthrough");
      }
      // Recursive advances one window per forward: there is no per-step batch to
      // aggregate, so the per-step layout is direct-only.
      if (schema.inputLayout == TabularSchema::InputLayout::PerStep) {
        invalid("multiStep recursive does not support inputLayout perStep");
      }
    } else if (findField(root, "feedbackColumn") != nullptr ||
               findField(root, "knownFutureColumns") != nullptr) {
      invalid("feedbackColumn and knownFutureColumns are only valid for multiStep recursive");
    }
  } else {
    for (const char* key : {"windowLength", "horizon", "stride", "target", "windowing",
                            "inputLayout", "multiStep", "sequenceColumn",
                            "knownFutureColumns", "feedbackColumn", "stepAggregation"}) {
      if (findField(root, key) != nullptr) {
        invalid(std::string(key) + " is only valid for the forecasting task");
      }
    }
  }

  if (const auto* tc = findField(root, "timeColumn")) {
    if (!tc->isString() || tc->string().empty()) {
      invalid("timeColumn must be a non-empty column name");
    }
    schema.timeColumn = tc->string();
  }
  // Forecasting slices one ordered sequence: the window order is the timeColumn
  // order, never the input row order. Reject a schema that omits it at load.
  if (schema.task == Task::Forecasting && !schema.timeColumn) {
    throw TabularException(TabularErrorCode::MissingTimeColumn,
                           "forecasting requires a timeColumn");
  }
  if (const auto* sb = findField(root, "sortBy")) {
    if (!sb->isArray()) invalid("sortBy must be an array");
    for (const auto& item : sb->items()) {
      if (!item.isString()) invalid("sortBy entries must be strings");
      schema.sortBy.push_back(item.string());
    }
  }
  if (const auto* rk = findField(root, "rowKey")) {
    if (!rk->isString() || rk->string().empty()) {
      invalid("rowKey must be a non-empty column name");
    }
    schema.rowKey = rk->string();
  }
  if (const auto* cal = findField(root, "calendar")) {
    if (!cal->isObject()) invalid("calendar must be an object");
    schema.calendar = parseCalendar(*cal);
  }

  const auto& features = requireField(root, "features");
  if (!features.isObject()) invalid("\"features\" must be an object");
  rejectUnknownKeys(features, {"continuous", "categorical"}, "features");
  const auto* continuous = findField(features, "continuous");
  const auto* categorical = findField(features, "categorical");
  if (continuous != nullptr) {
    if (!continuous->isArray()) invalid("features.continuous must be an array");
    for (const auto& item : continuous->items()) schema.continuous.push_back(parseContinuous(item));
  }
  if (categorical != nullptr) {
    if (!categorical->isArray()) invalid("features.categorical must be an array");
    for (const auto& item : categorical->items()) schema.categorical.push_back(parseCategorical(item));
  }
  for (const auto& f : schema.continuous) {
    if ((f.resetPeriod == ResetPeriod::Week || f.resetPeriod == ResetPeriod::FiscalYear) &&
        !schema.calendar) {
      invalid("feature \"" + f.name + "\": reset period week|fiscal_year requires a schema calendar");
    }
  }
  const auto& inputs = requireField(root, "inputs");
  if (!inputs.isArray()) invalid("\"inputs\" must be an array");
  for (const auto& item : inputs.items()) schema.inputs.push_back(parseInput(item));

  // Binding columns name the feature positions the model consumes. A column
  // names an output feature (a FeatureRow key), never a raw source column; the
  // raw source cells are read from the JS row and never written back as output.
  std::unordered_set<std::string> boundFeatures;
  for (const auto& binding : schema.inputs) {
    for (const auto& column : binding.columns) {
      if (!boundFeatures.insert(column).second) {
        invalid("input binding \"" + binding.name + "\" column \"" + column +
                "\" is duplicated");
      }
    }
  }

  std::unordered_set<std::string> featureNames;
  // Continuous nodes that feed another node through a `feature` reference are
  // valid intermediate DAG products: they need not be consumed by a binding
  // directly. Only an isolated feature (bound to nothing, referenced by nothing)
  // is rejected.
  std::unordered_set<std::string> referencedByFeature;
  for (const auto& feature : schema.continuous) {
    if (feature.inputs) {
      for (const auto& ref : *feature.inputs) {
        if (ref.kind == RefKind::Feature) referencedByFeature.insert(ref.name);
      }
    }
  }
  auto registerFeature = [&](const std::string& name, const std::string& kind) {
    if (!featureNames.insert(name).second) {
      invalid(kind + " feature \"" + name + "\" is declared more than once");
    }
    if (!boundFeatures.count(name) && !referencedByFeature.count(name)) {
      invalid(kind + " feature \"" + name + "\" is not consumed by any input binding");
    }
  };
  for (const auto& feature : schema.continuous) registerFeature(feature.name, "continuous");
  for (const auto& feature : schema.categorical) registerFeature(feature.name, "categorical");

  // Period operators, the time trend axis, and period-reset cumsum order / match
  // by the schema time column (§5.7); it is required and rejected at load when absent.
  for (const auto& feature : schema.continuous) {
    const bool needsTime = feature.op == "yoy" || feature.op == "mom" ||
                           (feature.op == "trend_slope" &&
                            feature.slopeAxis == schema::SlopeAxis::Time) ||
                           (feature.op == "cumsum" &&
                            feature.resetPeriod != schema::ResetPeriod::None);
    if (needsTime && !schema.timeColumn) {
      throw TabularException(TabularErrorCode::MissingTimeColumn,
                             "schema: feature \"" + feature.name + "\" requires a timeColumn");
    }
  }

  // A binding column that names no declared feature is a dangling reference;
  // reject it at load instead of waiting for the binder to miss a FeatureRow key.
  for (const auto& column : boundFeatures) {
    if (!featureNames.count(column)) {
      invalid("input binding column \"" + column + "\" does not match any declared feature");
    }
  }

  // Validate the feature dependency DAG and record the topological execution
  // order (§5.10): references resolve, no self/dangling/duplicate dependency,
  // no cycle.
  schema.executionOrder = topologicalOrder(schema);

  // §16.4.5 future-known covariate policy. A recursive run advances one step at a
  // time past the observed series, so every raw column the model reads must have
  // a horizon value: the fed-back target, the time axis, or a column the caller
  // declared in knownFutureColumns. An unlisted column would leave the future
  // step with a missing input, so reject it at load instead of at run time.
  if (schema.task == Task::Forecasting &&
      schema.multiStep == TabularSchema::MultiStep::Recursive) {
    std::unordered_set<std::string> supplied;
    supplied.insert(*schema.feedbackColumn);
    if (schema.timeColumn) supplied.insert(*schema.timeColumn);
    if (schema.sequenceColumn) supplied.insert(*schema.sequenceColumn);
    for (const auto& column : schema.knownFutureColumns) supplied.insert(column);

    std::unordered_map<std::string, const ContinuousFeature*> byName;
    for (const auto& feature : schema.continuous) byName.emplace(feature.name, &feature);
    std::function<void(const std::string&, std::unordered_set<std::string>&)> collectSources =
        [&](const std::string& name, std::unordered_set<std::string>& out) {
          const auto found = byName.find(name);
          if (found == byName.end()) return;
          const auto& feature = *found->second;
          std::vector<FeatureRef> refs;
          if (feature.inputs) {
            refs = *feature.inputs;
          } else {
            for (const auto& source : feature.source) {
              refs.push_back(FeatureRef{RefKind::Column, source});
            }
          }
          for (const auto& ref : refs) {
            if (ref.kind == RefKind::Column) {
              out.insert(ref.name);
            } else {
              collectSources(ref.name, out);
            }
          }
        };
    std::unordered_set<std::string> sources;
    for (const auto& column : boundFeatures) {
      if (byName.count(column)) collectSources(column, sources);
    }
    for (const auto& feature : schema.categorical) {
      if (boundFeatures.count(feature.name)) sources.insert(feature.source);
    }
    for (const auto& source : sources) {
      if (!supplied.count(source)) {
        invalid("recursive forecasting reads column \"" + source +
                "\" past the observed series; list it in knownFutureColumns or make it "
                "the feedbackColumn");
      }
    }

    // The window's last row is the horizon row: it holds the known covariates but
    // no observed feedback value yet. A feature that reads the feedback column
    // directly would need that unknown cell, so only a `lag` may touch it.
    for (const auto& feature : schema.continuous) {
      if (feature.op == "lag" || feature.inputs.has_value()) continue;
      for (const auto& source : feature.source) {
        if (source == *schema.feedbackColumn) {
          invalid("recursive forecasting feature \"" + feature.name +
                  "\" reads the feedbackColumn \"" + *schema.feedbackColumn +
                  "\" raw; use op \"lag\" so the horizon row stays resolvable");
        }
      }
    }
    for (const auto& feature : schema.categorical) {
      if (feature.source == *schema.feedbackColumn && boundFeatures.count(feature.name)) {
        invalid("recursive forecasting categorical feature \"" + feature.name +
                "\" reads the feedbackColumn \"" + *schema.feedbackColumn +
                "\" raw; use a lag on it instead");
      }
    }
  }

  schema.output = parseOutput(requireField(root, "output"), schema.task);
  if (schema.task == Task::Forecasting) {
    schema.output.horizon = horizonValue;
    validateOutputBinding(schema.output);
  }
  return schema;
}

bool schemaUsesFutureRows(const TabularSchema& schema) {
  for (const auto& feature : schema.continuous) {
    if (feature.scope == ShareScope::Batch) return true;
  }
  return false;
}

bool schemaAllowsFutureRows(const TabularSchema& schema) {
  if (schemaUsesFutureRows(schema)) return true;
  for (const auto& feature : schema.continuous) {
    if (feature.alignment &&
        feature.alignment->kind == AlignmentKind::Nearest) {
      return true;
    }
  }
  return false;
}

}  // namespace nitro::onnx::tabular::schema
