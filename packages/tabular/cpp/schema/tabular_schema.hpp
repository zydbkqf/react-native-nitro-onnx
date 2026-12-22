#pragma once

#include <optional>
#include <string>
#include <vector>

namespace nitro::onnx::tabular::schema {

// Mirror of the TypeScript contract in src/specs/OnnxTabular.nitro.ts (design
// §8, §9.1). These are the parsed schema/manifest shapes the native side owns
// after load. The M1 reader accepts only the raw direct-read subset; derived
// operators, categorical encoding and history/window config arrive with the M2
// feature layer and are rejected at load.

enum class Task { Classification, Regression };

enum class OutputKind { Probabilities, Logits, Regression };

enum class Activation { Identity, Softmax, Sigmoid };

/** P0 two-dimensional [N, F]; one scalar feature position per column (§8.1.1). */
struct InputBinding {
  std::string name;
  std::string dtype;
  // Axis entries: "N" is the dynamic batch axis; every other entry is a fixed
  // integer dimension.
  std::vector<std::string> shape;
  std::vector<std::string> columns;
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
