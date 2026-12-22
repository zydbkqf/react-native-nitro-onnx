#pragma once

#include <optional>
#include <string>
#include <vector>

namespace nitro::onnx::tabular::schema {

// Mirror of the TypeScript contract in src/specs/OnnxTabular.nitro.ts (design
// §8, §9.1). These are the parsed schema/manifest shapes the native side owns
// after load; the feature-calculation layer (M2) fills in operator-specific
// fields beyond the M1 single-row subset.

enum class Task { Classification, Regression };

enum class OutputKind { Probabilities, Logits, Regression };

enum class Activation { Identity, Softmax, Sigmoid };

enum class CastKind { SafeWiden, Float64ToFloat32 };

struct CastSpec {
  CastKind kind;
  // float64_to_float32 only: precisionLoss must be "allow".
  bool precisionLossAllow = false;
};

/** P0 two-dimensional [N, F]; one scalar feature position per column (§8.1.1). */
struct InputBinding {
  std::string name;
  std::string dtype;
  // Axis entries: "N" is the dynamic batch axis; every other entry is a fixed
  // integer dimension.
  std::vector<std::string> shape;
  std::vector<std::string> columns;
  std::optional<CastSpec> cast;
};

struct OutputBinding {
  Task task;
  std::string name;
  std::string dtype;
  OutputKind kind;
  Activation activation;
  std::optional<int> classAxis;
  std::vector<std::string> labels;
  // Present only for the single-column binary form [N,1].
  std::optional<int> positiveClassIndex;
};

struct CalendarSpec {
  std::string timezone;
  std::string dateFormat;
  std::string timestampUnit;  // second | millisecond
  std::string weekStartsOn;   // monday | sunday
  int fiscalYearStartMonth = 1;
  std::string leapDayPolicy;  // previous_day | omit
  std::string ambiguousTimePolicy;   // reject
  std::string nonexistentTimePolicy;  // reject
};

struct CategoricalFeature {
  std::string name;
  std::string source;
  std::optional<std::string> vocab;
  int unknownId = 0;
  int missingId = 0;
};

// M1 single-row feature: the operator and its source columns are recorded; the
// M2 feature layer extends this with operator-specific windows / grouping /
// transforms.
struct ContinuousFeature {
  std::string name;
  std::string op;  // raw | ratio | difference | share | unit_price | time_component | ...
  std::vector<std::string> source;
};

struct TabularSchema {
  Task task;
  std::optional<std::string> timeColumn;
  std::optional<CalendarSpec> calendar;
  std::vector<std::string> sortBy;
  std::optional<std::string> rowKey;
  std::vector<ContinuousFeature> continuous;
  std::vector<CategoricalFeature> categorical;
  std::vector<InputBinding> inputs;
  OutputBinding output;
};

// §14.1 manifest. Hashes are computed over raw file bytes.
struct Manifest {
  std::string schemaRevision;
  std::string schemaSha256;
  std::string modelSha256;
  // Package-relative model file name; empty means the conventional `model.onnx`.
  std::string modelFile;
  bool usesFutureRows = false;
  std::vector<std::pair<std::string, std::string>> assets;  // path -> sha256
};

// Load-time checks that need only the parsed schema (§8.2.1 labels / kind ×
// activation rules). Throws TabularException(ConfigInvalid, ...) on a violation.
void validateOutputBinding(const OutputBinding& output);

}  // namespace nitro::onnx::tabular::schema
