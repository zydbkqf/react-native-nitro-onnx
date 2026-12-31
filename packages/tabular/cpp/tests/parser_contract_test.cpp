// Host-side regression for the load-time rejection paths the M1 parser /
// manifest / contract enforce. These TUs do not link ONNX Runtime, so they build
// and run on the host with the core headers only.
//
// Run via `npm run test:parser` (see package.json); the test binary compiles the
// pure-logic TUs under cpp/ and asserts each rejected sample surfaces the coded
// TabularException rather than being silently ignored.

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unistd.h>

#include "TabularErrors.hpp"
#include "assets/json.hpp"
#include "base/date_format.hpp"
#include "base/tzdb_zones.hpp"
#include "engine/cell.hpp"
#include "engine/calendar.hpp"
#include "engine/batch_limit.hpp"
#include "engine/contract.hpp"
#include "engine/feature_engine.hpp"
#include "engine/streaming_policy.hpp"
#include "engine/quant_codec.hpp"
#include "engine/output_reader.hpp"
#include "engine/tabular_engine.hpp"
#include "engine/value_cast.hpp"
#include "engine/vocab_lookup.hpp"
#include "package/manifest.hpp"
#include "package/provider_gate.hpp"
#include "platform/absolute_file.hpp"
#include "platform/materialized_dir.hpp"
#include "platform/process_memory.hpp"
#include "schema/schema_parser.hpp"
#include "state/TabularLoadState.hpp"

namespace schema = nitro::onnx::tabular::schema;
namespace package = nitro::onnx::tabular::package;
namespace engine = nitro::onnx::tabular::engine;
namespace base = nitro::onnx::tabular::base;
namespace assets = nitro::onnx::tabular::assets;
namespace platform = nitro::onnx::tabular::platform;
namespace core = nitro_onnx::core;

using nitro::onnx::tabular::TabularErrorCode;
using nitro::onnx::tabular::TabularException;
using nitro::onnx::tabular::tabularErrorCodeName;

// Host scenarios below carry no categorical features; an empty vocab map keeps the
// FeatureEngine constructor signature aligned with the loaded-package path.
static const std::unordered_map<std::string, engine::VocabLookup> emptyVocabs;
using nitro::onnx::tabular::TabularLoadState;
using nitro::onnx::tabular::LoadClaim;
using nitro::onnx::tabular::UnloadClaim;
using nitro::onnx::tabular::admitRun;
using nitro::onnx::tabular::beginUnload;
using nitro::onnx::tabular::finishUnload;

static int failures = 0;
static int checks = 0;

static void recordFailure(const std::string& label, const std::string& detail) {
  ++failures;
  std::printf("FAIL [%s]: %s\n", label.c_str(), detail.c_str());
}

static void checkCode(const TabularException& e, TabularErrorCode expected,
                      const std::string& label) {
  ++checks;
  if (e.code() != expected) {
    recordFailure(label, std::string("expected ") + tabularErrorCodeName(expected) + " but got " +
                             tabularErrorCodeName(e.code()));
  }
}

static void expectSchemaCode(std::string_view json, TabularErrorCode expected,
                             std::string_view label) {
  try {
    schema::parseSchema(json, "schema.json");
    recordFailure(std::string(label), "did not throw");
  } catch (const TabularException& e) {
    checkCode(e, expected, std::string(label));
  } catch (const std::exception& e) {
    recordFailure(std::string(label), std::string("unexpected std::exception: ") + e.what());
  }
}

static void expectManifestCode(std::string_view json, TabularErrorCode expected,
                               std::string_view label) {
  try {
    package::parseManifest(json, "manifest.json");
    recordFailure(std::string(label), "did not throw");
  } catch (const TabularException& e) {
    checkCode(e, expected, std::string(label));
  } catch (const std::exception& e) {
    recordFailure(std::string(label), std::string("unexpected std::exception: ") + e.what());
  }
}

static void expectCalendarCode(std::string_view calendar, const std::string& label) {
  std::string json =
      "{\"task\":\"classification\",\"calendar\":" + std::string(calendar) +
      ",\"features\":{\"continuous\":[]},\"inputs\":[],"
      "\"output\":{\"task\":\"classification\",\"name\":\"p\",\"dtype\":\"float32\","
      "\"kind\":\"probabilities\",\"activation\":\"identity\",\"labels\":[\"否\",\"是\"]}}";
  expectSchemaCode(json, TabularErrorCode::ConfigInvalid, label);
}

static const char* kValidClassificationSchema =
    R"({
      "task": "classification",
      "features": {
        "continuous": [{"name": "f0", "op": "raw", "source": ["f0"]}]
      },
      "inputs": [{"name": "input", "dtype": "float32", "shape": ["N", 1], "columns": ["f0"]}],
      "output": {"task": "classification", "name": "probabilities", "dtype": "float32",
                 "kind": "probabilities", "activation": "identity", "labels": ["否", "是"]}
    })";

static const char* kValidManifest =
    R"({
      "schemaRevision": "v1",
      "schemaSha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "modelSha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
      "usesFutureRows": false,
      "assets": {}
    })";

static void validSamplesParse() {
  ++checks;
  try {
    schema::parseSchema(kValidClassificationSchema, "schema.json");
  } catch (const TabularException& e) {
    recordFailure("valid schema", e.what());
  }
  ++checks;
  try {
    package::parseManifest(kValidManifest, "manifest.json");
  } catch (const TabularException& e) {
    recordFailure("valid manifest", e.what());
  }
}

static void schemaRejections() {
  // A deferred operator (not in this slice) is rejected at load.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"x","op":"expanding_mean","source":["a"]}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["x"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::TransformInvalid, "deferred operator");

  // A deferred field on a continuous feature must not be silently dropped.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"],"grouping":{}}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "unknown continuous field");

  // Load-time transform bounds: standard std=0, minmax max==min, clip min>max.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"],"transform":[{"kind":"standard","mean":0,"std":0}]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "standard std zero");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"],"transform":[{"kind":"minmax","min":5,"max":5}]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "minmax degenerate range");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"],"transform":[{"kind":"clip","min":3,"max":1}]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "clip min above max");

  // A feature element that is not an object (string here) must be rejected.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":["f0"]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "continuous element not an object");

  // `features.continuous` present but not an array.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":{"name":"f0"}},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "continuous not an array");

  // A cast field is not implemented in M1.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"],"cast":{"kind":"safe_widen"}}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::TransformInvalid, "input cast rejected");

  // timeColumn is an accepted schema-level field for period / window operators.
  {
    const auto json = R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})";
    ++checks;
    try {
      schema::parseSchema(json, "schema.json");
    } catch (const TabularException& e) {
      recordFailure("timeColumn accepted", std::string("threw ") + tabularErrorCodeName(e.code()));
    }
  }

  // `features.categorical` present but not an array.
  expectSchemaCode(
      R"({"task":"classification","features":{"categorical":{"name":"f3"}},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f3"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "categorical not an array");

  // The output task must agree with the schema-level task.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"regression","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "output task mismatch");

  // A non-string output task is rejected, not silently ignored.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":5,"name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "non-string output task");

  // labels present but not an array must be rejected.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":{"0":"否"}}})",
      TabularErrorCode::ConfigInvalid, "labels not an array");

  // classAxis other than the last axis (1) is not supported in M1.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","classAxis":0,"labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "classAxis unsupported");

  // A regression output must not carry classification-only fields.
  expectSchemaCode(
      R"({"task":"regression","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"name":"y","dtype":"float32","kind":"regression","activation":"identity","labels":["a"]}})",
      TabularErrorCode::ConfigInvalid, "regression labels");

  // Forecasting output must not declare the classification task / labels.
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":3,"horizon":2,"features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",3,1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "forecasting classification output");

  // probabilities paired with softmax is an illegal combination.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"softmax","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "probabilities + softmax");

  // Leading zero in a JSON number is not valid RFC 8259.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"],"unit":001}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "leading-zero number");

  // unknownId must differ from missingId; the two fallbacks are distinct slots.
  expectSchemaCode(
      R"({"task":"classification","features":{"categorical":[{"name":"f3","source":"f3","vocab":"vocab/f3.json","unknownId":-1,"missingId":-1}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f3"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "categorical unknownId equals missingId");

  // A categorical feature without a registered vocab asset cannot be encoded.
  expectSchemaCode(
      R"({"task":"classification","features":{"categorical":[{"name":"f3","source":"f3","unknownId":-1,"missingId":-2}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f3"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "categorical missing vocab");

  // An output feature no input binding column carries would be silently ignored;
  // reject it at load. Columns name features, not raw source columns.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"ghost","op":"raw","source":["ghost"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "unbound continuous feature");

  // A derived feature whose name is not listed in any binding column cannot be
  // consumed by the model; columns must name the feature, not the source column.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"debt_ratio","op":"ratio","source":["debt","income"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["debt","income"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "derived feature not bound by name");

  // Two features must not share a name: the second would overwrite the first in
  // the FeatureRow.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"dup","op":"raw","source":["dup"]},{"name":"dup","op":"difference","source":["a","b"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",2],"columns":["dup","a","b"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "duplicate continuous feature name");

  // A continuous and a categorical feature must not share a name either.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"region","op":"raw","source":["region"]}],"categorical":[{"name":"region","source":"region","vocab":"vocab/r.json","unknownId":9,"missingId":-1}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["region"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "cross-type duplicate feature name");

  // A binding must not list the same feature column twice.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",2],"columns":["f0","f0"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "duplicate binding column");

  // A column that names no declared feature is a dangling reference.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",2],"columns":["f0","ghost"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "dangling binding column");

  // An empty source column identifier is rejected.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":[""]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "empty source identifier");

  // An empty binding column identifier is rejected.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":[""]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "empty binding column");

  // A trailing comma inside an array is not valid JSON.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]},]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "trailing array comma");

  // Content after the JSON document must not be accepted.
  expectSchemaCode(
      std::string(kValidClassificationSchema) + "x",
      TabularErrorCode::ConfigInvalid, "trailing content");

  // An unknown field under `features` must not be silently dropped.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}],"embedding":[],"normalization":{}},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "unknown features field");

  // A raw feature must bind to exactly one source column.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["a","b"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",2],"columns":["a","b"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "raw multiple sources");

  // M1 has no alias layer: a raw feature name must equal its source column.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"normalized_income","op":"raw","source":["income"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["income"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "raw alias name");
}

static void manifestRejections() {
  // Empty schemaRevision is rejected.
  expectManifestCode(
      R"({"schemaRevision":"","schemaSha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","modelSha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","usesFutureRows":false,"assets":{}})",
      TabularErrorCode::ManifestInvalid, "empty schemaRevision");

  // A malformed top-level digest is a manifest defect, not a hash mismatch.
  expectManifestCode(
      R"({"schemaRevision":"v1","schemaSha256":"not-a-sha","modelSha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","usesFutureRows":false,"assets":{}})",
      TabularErrorCode::ManifestInvalid, "malformed schema digest");

  // A manifest without a revision field is a manifest defect.
  expectManifestCode(
      R"({"schemaSha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","modelSha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","usesFutureRows":false,"assets":{}})",
      TabularErrorCode::ManifestInvalid, "missing revision");

  // `assets` must be an object.
  expectManifestCode(
      R"({"schemaRevision":"v1","schemaSha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","modelSha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","usesFutureRows":false,"assets":[]})",
      TabularErrorCode::ManifestInvalid, "assets not an object");

  // A malformed asset digest is classified the same way.
  expectManifestCode(
      R"({"schemaRevision":"v1","schemaSha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","modelSha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","usesFutureRows":false,"assets":{"vocab/f3.json":"zzz"}})",
      TabularErrorCode::ManifestInvalid, "malformed asset digest");

  // An asset path that escapes the package root is rejected as a path escape.
  expectManifestCode(
      R"({"schemaRevision":"v1","schemaSha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","modelSha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","usesFutureRows":false,"assets":{"../vocab.json":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}})",
      TabularErrorCode::AssetPathEscape, "escaping asset path");
}

static core::TensorInfo tensorInfo(std::string_view name, core::DType dtype,
                                   std::initializer_list<int64_t> shape) {
  core::TensorInfo info;
  info.name = std::string(name);
  info.dtype = dtype;
  info.shape = std::vector<int64_t>(shape);
  return info;
}

static void contractDtypeRejection() {
  // The parser stores the dtype string; the contract must reject a dtype outside
  // the boundary whitelist at load instead of building a float32 buffer later in
  // Run. Inputs accept float / half / quantized int8 / uint8 plus a plain integer
  // index (int32 / int64); outputs keep the float / quantized boundary only.
  const std::pair<std::string, core::DType> inputRejected[] = {
      {"int16", core::DType::Int16},   {"uint16", core::DType::UInt16},
      {"uint32", core::DType::UInt32}, {"float64", core::DType::Float64},
      {"bool", core::DType::Bool},
  };
  for (const auto& [dtypeStr, metaDtype] : inputRejected) {
    const std::string json =
        R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":")" +
        dtypeStr + R"(","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})";
    auto schema = schema::parseSchema(json, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", metaDtype, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("probabilities", core::DType::Float32, {-1, 2}));

    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("input dtype rejected " + dtypeStr, "did not reject " + dtypeStr + " dtype");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::DtypeCastRejected, "input dtype rejected " + dtypeStr);
    }
  }

  // A plain integer dtype is rejected on the output boundary: the decoder maps
  // the tensor back to a float buffer before the activation / probability rules.
  const std::pair<std::string, core::DType> outputRejected[] = {
      {"int32", core::DType::Int32},
      {"int64", core::DType::Int64},
  };
  for (const auto& [dtypeStr, metaDtype] : outputRejected) {
    const std::string json =
        R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":")" +
        dtypeStr + R"(","kind":"probabilities","activation":"identity","labels":["否","是"]}})";
    auto schema = schema::parseSchema(json, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("probabilities", metaDtype, {-1, 2}));

    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("output dtype rejected " + dtypeStr, "did not reject output " + dtypeStr);
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::DtypeCastRejected, "output dtype rejected " + dtypeStr);
    }
  }

  // Plain integer indexes are accepted on the input boundary when the metadata
  // matches the declared dtype.
  const std::pair<std::string, core::DType> inputAccepted[] = {
      {"int32", core::DType::Int32},
      {"int64", core::DType::Int64},
  };
  for (const auto& [dtypeStr, metaDtype] : inputAccepted) {
    const std::string json =
        R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":")" +
        dtypeStr + R"(","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})";
    auto schema = schema::parseSchema(json, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", metaDtype, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("probabilities", core::DType::Float32, {-1, 2}));

    ++checks;
    try {
      engine::resolveContract(schema, metadata);
    } catch (const TabularException& e) {
      recordFailure("input dtype accepted " + dtypeStr, e.what());
    }
  }

  // The float32 positive path resolves against matching metadata.
  const std::string fp32Json =
      R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})";
  auto fp32Schema = schema::parseSchema(fp32Json, "schema.json");
  core::ModelMetadata fp32Meta;
  fp32Meta.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, 1}));
  fp32Meta.outputs.push_back(tensorInfo("probabilities", core::DType::Float32, {-1, 2}));
  ++checks;
  try {
    engine::resolveContract(fp32Schema, fp32Meta);
  } catch (const TabularException& e) {
    recordFailure("float32 contract", e.what());
  }
}

static void contractQuantRejection() {
  // int8 with a non-positive scale must be rejected at load.
  {
    const std::string json =
        R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"int8","scale":0,"zeroPoint":0,"shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})";
    auto schema = schema::parseSchema(json, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Int8, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("probabilities", core::DType::Float32, {-1, 2}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("int8 zero scale", "did not reject non-positive scale");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "int8 zero scale");
    }
  }

  // uint8 zero-point above 255 is rejected.
  {
    const std::string json =
        R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"uint8","scale":0.01,"zeroPoint":256,"shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})";
    auto schema = schema::parseSchema(json, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::UInt8, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("probabilities", core::DType::Float32, {-1, 2}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("uint8 zp out of range", "did not reject zero-point outside [0,255]");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "uint8 zp out of range");
    }
  }

  // int8 with legal parameters resolves against matching int8 metadata.
  {
    const std::string json =
        R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"int8","scale":0.1,"zeroPoint":0,"shape":["N",1],"columns":["f0"]}],"output":{"task":"classification","name":"probabilities","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})";
    auto schema = schema::parseSchema(json, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Int8, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("probabilities", core::DType::Float32, {-1, 2}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
    } catch (const TabularException& e) {
      recordFailure("int8 legal contract", e.what());
    }
  }
}

static const char* kRegressionSchemaJson =
    R"({"task":"regression","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"regression","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})";

static void contractRejections() {
  // A model input that the schema names but the metadata does not expose is a
  // contract mismatch rather than a silent later failure in Run.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("other", core::DType::Float32, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("missing input", "did not reject unknown model input");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "missing input");
    }
  }

  // A static batch extent in [1, kMaxStaticBatch] resolves; a static extent of K
  // pairs with a static output of the same K (the engine chunks the rows).
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {4, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {4, 1}));
    ++checks;
    try {
      const auto contract = engine::resolveContract(schema, metadata);
      if (contract.dynamicBatch || contract.fixedBatch != 4) {
        recordFailure("static batch 4", "static batch 4 did not resolve to fixedBatch=4");
      }
    } catch (const TabularException& e) {
      recordFailure("static batch 4", e.what());
    }
  }

  // A static batch above kMaxStaticBatch is rejected at load.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(
        tensorInfo("input", core::DType::Float32, {engine::kMaxStaticBatch + 1, 1}));
    metadata.outputs.push_back(
        tensorInfo("y", core::DType::Float32, {engine::kMaxStaticBatch + 1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("static batch too large", "did not reject a static batch above the limit");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::StaticBatchUnsupported, "static batch too large");
    }
  }

  // A static output extent that differs from the input static batch is a contract
  // mismatch: the engine feeds exactly K rows per forward.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {4, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("static output extent", "did not reject a static output of 1 for batch 4");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "static output extent");
    }
  }

  // A static batch of 1 pairs with a static output of 1 and resolves for the
  // per-row path; the run-time row-count guard sits in the engine predict.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {1, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
    } catch (const TabularException& e) {
      recordFailure("static batch 1", e.what());
    }
  }

  // A static batch of 1 must pair with a static output of 1; a dynamic output
  // for a static input is a contract mismatch.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {1, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("static input dynamic output", "did not reject dynamic output for static input");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "static input dynamic output");
    }
  }

  // A zero batch axis is not a valid extent and must be rejected.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {0, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("zero batch", "did not reject batch axis 0");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::StaticBatchUnsupported, "zero batch");
    }
  }

  // A batch axis below -1 is not the ONNX dynamic marker and must be rejected.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-2, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("negative batch", "did not reject batch axis below -1");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::StaticBatchUnsupported, "negative batch");
    }
  }

  // A dynamic input must pair with a dynamic output; a static output batch is a
  // contract mismatch.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("output static batch", "did not reject static output batch for dynamic input");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "output static batch");
    }
  }

  // The input feature axis must be a fixed metadata extent; a dynamic -1 feature
  // dimension must not skip the load-time shape check.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, -1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("dynamic feature axis", "did not reject dynamic input feature axis");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "dynamic feature axis");
    }
  }

  // A regression output must carry a single value column.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 2}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("regression width", "did not reject multi-column regression");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "regression width");
    }
  }

  // A regression output width must be fixed; a dynamic -1 value column is rejected.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, -1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("dynamic output width", "did not reject dynamic regression output width");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "dynamic output width");
    }
  }

  // A rank-0 / empty-shape metadata entry must be rejected as a mismatch
  // before any axis is accessed, not read out of bounds.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("rank-0 input", "did not reject rank-0 metadata entry");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "rank-0 input");
    }
  }

  // The accepted M1 form is dynamic batch on both input and output with fixed
  // matching feature/output widths.
  {
    auto schema = schema::parseSchema(kRegressionSchemaJson, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, 1}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 1}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
    } catch (const TabularException& e) {
      recordFailure("dynamic batch 1", e.what());
    }
  }
}

static void containmentPathChecks() {
  namespace fs = std::filesystem;
  const fs::path base = fs::temp_directory_path() / ("tabular_contain_" + std::to_string(::getpid()));
  const fs::path root = base / "root";
  const fs::path outside = base / "outside";
  std::error_code ec;
  fs::create_directories(root, ec);
  fs::create_directories(outside, ec);
  std::ofstream(root / "inside.txt") << "x";
  std::ofstream(outside / "secret.txt") << "y";
  fs::create_symlink(outside / "secret.txt", root / "link.txt", ec);

  ++checks;
  try {
    platform::requireContainedPath(root.string(), "inside.txt");
  } catch (const TabularException& e) {
    recordFailure("contained inside", e.what());
  }

  ++checks;
  try {
    platform::requireContainedPath(root.string(), "link.txt");
    recordFailure("symlink escape", "did not reject symlink escape");
  } catch (const TabularException& e) {
    checkCode(e, TabularErrorCode::AssetPathEscape, "symlink escape");
  }

  ++checks;
  try {
    platform::requireContainedPath(root.string(), "missing.txt");
    recordFailure("missing file", "did not report missing");
  } catch (const TabularException& e) {
    checkCode(e, TabularErrorCode::AssetMissing, "missing file");
  }

  fs::remove_all(base, ec);
}

static void materializedDirChecks() {
  namespace fs = std::filesystem;
  const fs::path base = fs::temp_directory_path() / ("tabular_mat_" + std::to_string(::getpid()));
  std::error_code ec;

  auto first = platform::MaterializedDir::create(base.string());
  auto second = platform::MaterializedDir::create(base.string());

  ++checks;
  if (first->root() == second->root()) {
    recordFailure("exclusive session dir", "two sessions share the same cache root");
  }

  const std::string payload = "{\"labels\":[\"否\",\"是\"]}";
  const std::string target = first->materialize("vocab/f3.json", payload);
  ++checks;
  try {
    const std::string roundTrip = platform::readAbsoluteFile(target, "vocab");
    if (roundTrip != payload) {
      recordFailure("materialized bytes", "round-trip payload differs");
    }
  } catch (const TabularException& e) {
    recordFailure("materialized bytes", e.what());
  }

  ++checks;
  try {
    first->materialize("../escape.json", payload);
    recordFailure("escaping materialize", "did not reject escaping cache path");
  } catch (const TabularException& e) {
    checkCode(e, TabularErrorCode::AssetPathEscape, "escaping materialize");
  }

  first.reset();
  second.reset();
  fs::remove_all(base, ec);
}

static void stateMachineChecks() {
  using State = TabularLoadState;

  // LoadClaim on an already-loaded session rejects AlreadyLoaded.
  {
    std::mutex m;
    std::atomic<int> inFlight{0};
    State state = State::Loaded;
    ++checks;
    try {
      LoadClaim claim(m, state);
      recordFailure("claim loaded", "did not reject AlreadyLoaded");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::AlreadyLoaded, "claim loaded");
    }
  }

  // LoadClaim during Unloading rejects LoadInProgress (a reload cannot race the
  // stale teardown).
  {
    std::mutex m;
    State state = State::Unloading;
    ++checks;
    try {
      LoadClaim claim(m, state);
      recordFailure("claim unloading", "did not reject LoadInProgress");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::LoadInProgress, "claim unloading");
    }
  }

  // A claim that is released back by its destructor reverts Loading to Created.
  {
    std::mutex m;
    State state = State::Created;
    { LoadClaim claim(m, state); }
    ++checks;
    if (state != State::Created) recordFailure("claim revert", "claim did not revert on destructor");
  }

  // admitRun on Unloading is NotLoaded; on Loading is LoadInProgress.
  {
    std::mutex m;
    std::atomic<int> inFlight{0};
    State state = State::Unloading;
    ++checks;
    try {
      admitRun(m, state, inFlight);
      recordFailure("run unloading", "did not reject NotLoaded");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::NotLoaded, "run unloading");
    }
  }
  {
    std::mutex m;
    std::atomic<int> inFlight{0};
    State state = State::Loading;
    ++checks;
    try {
      admitRun(m, state, inFlight);
      recordFailure("run loading", "did not reject LoadInProgress");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::LoadInProgress, "run loading");
    }
  }

  // admitRun while another task is in flight rejects RunInProgress.
  {
    std::mutex m;
    std::atomic<int> inFlight{1};
    State state = State::Loaded;
    ++checks;
    try {
      admitRun(m, state, inFlight);
      recordFailure("run in flight", "did not reject RunInProgress");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::RunInProgress, "run in flight");
    }
  }

  // beginUnload: Loaded -> Unloading and claims teardown; repeating on Unloading
  // is an idempotent no-op.
  {
    std::mutex m;
    std::atomic<int> inFlight{0};
    State state = State::Loaded;
    ++checks;
    if (!beginUnload(m, state, inFlight)) recordFailure("unload loaded", "Loaded unload did not claim");
    ++checks;
    if (state != State::Unloading) recordFailure("unload state", "state not Unloading");
    ++checks;
    if (beginUnload(m, state, inFlight)) recordFailure("unload repeat", "repeat Unloading should be no-op");
  }

  // beginUnload while a run is in flight rejects UnloadInFlight.
  {
    std::mutex m;
    std::atomic<int> inFlight{1};
    State state = State::Loaded;
    ++checks;
    try {
      beginUnload(m, state, inFlight);
      recordFailure("unload in flight", "did not reject UnloadInFlight");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::UnloadInFlight, "unload in flight");
    }
  }

  // finishUnload settles Unloading -> Unloaded and leaves Loaded untouched.
  {
    std::mutex m;
    State state = State::Unloading;
    finishUnload(m, state);
    ++checks;
    if (state != State::Unloaded) recordFailure("finish unload", "Unloading did not settle to Unloaded");
    State loaded = State::Loaded;
    finishUnload(m, loaded);
    ++checks;
    if (loaded != State::Loaded) recordFailure("finish unload loaded", "Loaded was altered");
  }

  // An UnloadClaim that is not released reverts Unloading to Loaded when it
  // destructs (async task creation failed); a released claim leaves the state
  // for the async body to settle.
  {
    std::mutex m;
    std::atomic<int> inFlight{0};
    State state = State::Loaded;
    beginUnload(m, state, inFlight);
    { UnloadClaim claim(m, state); }
    ++checks;
    if (state != State::Loaded) recordFailure("unload claim rollback", "claim did not revert to Loaded");
  }
  {
    std::mutex m;
    std::atomic<int> inFlight{0};
    State state = State::Loaded;
    beginUnload(m, state, inFlight);
    { UnloadClaim claim(m, state); claim.release(); }
    ++checks;
    if (state != State::Unloading) recordFailure("unload claim release", "released claim altered state");
  }
}

static void valueCastChecks() {
  // 1.0 converts exactly.
  ++checks;
  {
    float out = 0.0f;
    if (!engine::tryConvertFloat32(1.0, out) || out != 1.0f) {
      recordFailure("cast 1.0", "1.0 did not round-trip");
    }
  }

  // float32 max stays finite after conversion.
  ++checks;
  {
    const float fmax = std::numeric_limits<float>::max();
    float out = 0.0f;
    if (!engine::tryConvertFloat32(static_cast<double>(fmax), out) || out != fmax) {
      recordFailure("cast float max", "float max did not round-trip");
    }
  }

  // A finite double beyond float32 range must be rejected, not handed to ORT as
  // Infinity: this is the overflow regression the converter guard targets.
  ++checks;
  {
    float out = 0.0f;
    if (engine::tryConvertFloat32(1e100, out)) {
      recordFailure("cast overflow", "did not reject double overflowing float32");
    }
  }

  ++checks;
  {
    float out = 0.0f;
    if (engine::tryConvertFloat32(std::numeric_limits<double>::quiet_NaN(), out)) {
      recordFailure("cast nan", "did not reject NaN");
    }
  }

  ++checks;
  {
    float out = 0.0f;
    if (engine::tryConvertFloat32(std::numeric_limits<double>::infinity(), out)) {
      recordFailure("cast inf", "did not reject Infinity");
    }
  }

  // Symmetric negative overflow: a finite double below -float32 max is rejected.
  ++checks;
  {
    float out = 0.0f;
    if (engine::tryConvertFloat32(-1e100, out)) {
      recordFailure("cast negative overflow", "did not reject negative double overflowing float32");
    }
  }

  // -float32 max stays finite after conversion.
  ++checks;
  {
    const float fmax = std::numeric_limits<float>::max();
    float out = 0.0f;
    if (!engine::tryConvertFloat32(-static_cast<double>(fmax), out) || out != -fmax) {
      recordFailure("cast negative float max", "-float max did not round-trip");
    }
  }

  // int32 index: an exact integer inside the int32 range round-trips.
  ++checks;
  {
    std::int32_t out = 0;
    const std::int32_t lo = std::numeric_limits<std::int32_t>::min();
    const std::int32_t hi = std::numeric_limits<std::int32_t>::max();
    if (!engine::tryConvertInt32(static_cast<double>(hi), out) || out != hi) {
      recordFailure("cast int32 max", "int32 max did not round-trip");
    }
    if (!engine::tryConvertInt32(static_cast<double>(lo), out) || out != lo) {
      recordFailure("cast int32 min", "int32 min did not round-trip");
    }
  }

  // int32: a non-integer, an out-of-range value, NaN and Infinity are rejected.
  ++checks;
  {
    std::int32_t out = 0;
    if (engine::tryConvertInt32(1.5, out)) recordFailure("cast int32 fractional", "did not reject non-integer");
    if (engine::tryConvertInt32(2147483648.0, out)) recordFailure("cast int32 overflow", "did not reject above int32 max");
    if (engine::tryConvertInt32(-2147483649.0, out)) recordFailure("cast int32 underflow", "did not reject below int32 min");
    if (engine::tryConvertInt32(std::numeric_limits<double>::quiet_NaN(), out)) recordFailure("cast int32 nan", "did not reject NaN");
    if (engine::tryConvertInt32(std::numeric_limits<double>::infinity(), out)) recordFailure("cast int32 inf", "did not reject Infinity");
  }

  // int64 index: exact integers inside the double safe-integer range round-trip.
  ++checks;
  {
    std::int64_t out = 0;
    const double safeMax = engine::kSafeIntegerMax;
    if (!engine::tryConvertInt64(safeMax, out) || out != static_cast<std::int64_t>(safeMax)) {
      recordFailure("cast int64 safe max", "2^53-1 did not round-trip");
    }
    if (!engine::tryConvertInt64(-safeMax, out) || out != -static_cast<std::int64_t>(safeMax)) {
      recordFailure("cast int64 safe min", "-(2^53-1) did not round-trip");
    }
  }

  // int64: beyond the 2^53-1 safe range, a non-integer and NaN are rejected;
  // out-of-range int64 values cannot be represented exactly by the double.
  ++checks;
  {
    std::int64_t out = 0;
    if (engine::tryConvertInt64(9007199254740992.0, out)) recordFailure("cast int64 beyond safe", "did not reject above 2^53-1");
    if (engine::tryConvertInt64(-9007199254740992.0, out)) recordFailure("cast int64 beyond safe neg", "did not reject below -(2^53-1)");
    if (engine::tryConvertInt64(2.5, out)) recordFailure("cast int64 fractional", "did not reject non-integer");
    if (engine::tryConvertInt64(std::numeric_limits<double>::quiet_NaN(), out)) recordFailure("cast int64 nan", "did not reject NaN");
  }
}

static void codecRoundTripChecks() {
  // Half <-> float round-trips for values exactly representable in half.
  const float halfValues[] = {0.0f, 1.0f, -1.0f, 0.5f, -0.25f, 2.0f, -2.0f};
  for (const float f : halfValues) {
    ++checks;
    const std::uint16_t half = engine::floatToHalf(f);
    const float back = engine::halfToFloat(half);
    if (std::abs(back - f) > 1e-3f) {
      recordFailure("half round-trip", "value did not survive half encode/decode");
    }
  }

  // Zero encodes to a zero half bit pattern.
  ++checks;
  if (engine::halfToFloat(engine::floatToHalf(0.0f)) != 0.0f) {
    recordFailure("half zero", "zero did not map to zero");
  }

  // int8 asymmetric quantization round-trip stays within half a quantization step.
  ++checks;
  {
    const double scale = 0.1;
    const double zp = 0.0;
    const double value = 0.5;
    const std::int32_t q = engine::quantizeInt(value, scale, zp, -128, 127);
    const double back = engine::dequantizeInt(q, scale, zp);
    if (std::abs(back - value) > scale * 0.5 + 1e-9) {
      recordFailure("int8 round-trip", "int8 quant/dequant drift exceeds one step");
    }
  }

  // uint8 zero-point midpoint maps zero back to zero.
  ++checks;
  {
    const double scale = 0.01;
    const double zp = 128.0;
    const std::int32_t q = engine::quantizeInt(0.0, scale, zp, 0, 255);
    if (q != 128 || engine::dequantizeInt(q, scale, zp) != 0.0) {
      recordFailure("uint8 zero-point", "zero did not sit on the zero-point code");
    }
  }

  // Out-of-range values clamp to the dtype range instead of wrapping.
  ++checks;
  {
    const std::int32_t high = engine::quantizeInt(1e9, 0.1, 0.0, -128, 127);
    const std::int32_t low = engine::quantizeInt(-1e9, 0.1, 0.0, 0, 255);
    if (high != 127 || low != 0) {
      recordFailure("quant clamp", "out-of-range code did not clamp to dtype bounds");
    }
  }
}

static void expectVocabCode(std::string_view json, TabularErrorCode code,
                            const std::string& label) {
  ++checks;
  try {
    const auto root = assets::parseJson(json, "vocab.json");
    engine::VocabLookup::parse(root);
    recordFailure(label, "did not throw");
  } catch (const TabularException& e) {
    checkCode(e, code, label);
  }
}

static void vocabLookupChecks() {
  // Unknown vocab field is rejected by allow-list, not silently ignored.
  expectVocabCode(
      R"({"values":["a","b"],"normalization":"lowercase"})",
      TabularErrorCode::ConfigInvalid, "vocab unknown field");

  // Duplicate value rejected.
  expectVocabCode(
      R"({"values":["a","a"]})",
      TabularErrorCode::ConfigInvalid, "vocab duplicate value");

  // Non-string entry rejected.
  expectVocabCode(
      R"({"values":["a",1]})",
      TabularErrorCode::ConfigInvalid, "vocab non-string entry");

  // Empty vocab is legal: every cell falls back to unknown/missing id.
  ++checks;
  try {
    const auto root = assets::parseJson(R"({"values":[]})", "vocab.json");
    engine::VocabLookup::parse(root);
  } catch (const TabularException& e) {
    recordFailure("empty vocab", std::string("threw: ") + e.what());
  }

  // Entry count above the configured limit rejected.
  std::string big = R"({"values":["v0")";
  for (int i = 1; i <= 65537; ++i) big += ",\"v" + std::to_string(i) + "\"";
  big += "]}";
  expectVocabCode(big, TabularErrorCode::ConfigInvalid, "vocab exceeds entry limit");
}

static schema::TabularSchema parseContinuousSchema(const std::string& continuous,
                                                   const std::string& columns) {
  std::string json =
      "{\"task\":\"classification\",\"features\":{\"continuous\":" + continuous +
      "},\"inputs\":[{\"name\":\"input\",\"dtype\":\"float32\",\"shape\":[\"N\",\"F\"],\"columns\":" +
      columns +
      "}],\"output\":{\"task\":\"classification\",\"name\":\"p\",\"dtype\":\"float32\","
      "\"kind\":\"probabilities\",\"activation\":\"identity\",\"labels\":[\"否\",\"是\"]}}";
  return schema::parseSchema(json, "schema.json");
}

static std::string calendarJson(const std::string& weekStartsOn, int fiscalMonth) {
  return "{\"timezone\":\"America/Los_Angeles\",\"dateFormat\":\"ISO\","
         "\"timestampUnit\":\"millisecond\",\"weekStartsOn\":\"" + weekStartsOn + "\","
         "\"fiscalYearStartMonth\":" + std::to_string(fiscalMonth) + ","
         "\"leapDayPolicy\":\"previous_day\",\"ambiguousTimePolicy\":\"reject\","
         "\"nonexistentTimePolicy\":\"reject\"}";
}

static schema::TabularSchema parseCalendarSchema(const std::string& continuous,
                                                 const std::string& calendar) {
  std::string json =
      "{\"task\":\"classification\",\"timeColumn\":\"t\",\"calendar\":" + calendar +
      ",\"features\":{\"continuous\":" + continuous +
      "},\"inputs\":[{\"name\":\"input\",\"dtype\":\"float32\",\"shape\":[\"N\",1],\"columns\":[\"cs\"]}],"
      "\"output\":{\"task\":\"classification\",\"name\":\"p\",\"dtype\":\"float32\",\"kind\":"
      "\"probabilities\",\"activation\":\"identity\",\"labels\":[\"否\",\"是\"]}}";
  return schema::parseSchema(json, "schema.json");
}

static engine::RawRow makeRow(std::initializer_list<std::pair<std::string, engine::CellValue>> cells) {
  engine::RawRow row;
  for (const auto& [k, v] : cells) row.emplace(k, v);
  return row;
}

static double requireFeature(const engine::FeatureMatrix& matrix, std::size_t row,
                             const std::string& name) {
  const double value = matrix.at(row, name);
  if (std::isnan(value)) { recordFailure(name, "feature absent from row"); return 0.0; }
  return value;
}

static void expectNear(double actual, double expected, const std::string& label) {
  ++checks;
  if (std::abs(actual - expected) > 1e-9) recordFailure(label, "value mismatch");
}

static void expectEngineCode(const schema::TabularSchema& schema, const engine::RawRow& row,
                             TabularErrorCode code, const std::string& label) {
  ++checks;
  try {
    engine::FeatureEngine featureEngine(schema, emptyVocabs);
    featureEngine.compute({row});
    recordFailure(label, "did not throw");
  } catch (const TabularException& e) {
    checkCode(e, code, label);
  }
}

static void featureEngineChecks() {
  // A: single-row arithmetic operators on numeric cells.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"diff","op":"difference","source":["a","b"]},)"
        R"({"name":"ratio","op":"ratio","source":["a","b"],"denominator":{"zero":"reject","negative":"reject"}},)"
        R"({"name":"unit","op":"unit_price","source":["c","d"]}])",
        R"(["diff","ratio","unit"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"a", engine::CellValue(6.0)}, {"b", engine::CellValue(2.0)},
                  {"c", engine::CellValue(100.0)}, {"d", engine::CellValue(5.0)}})});
    expectNear(requireFeature(rows, 0, "diff"), 4.0, "difference 6-2");
    expectNear(requireFeature(rows, 0, "ratio"), 3.0, "ratio 6/2");
    expectNear(requireFeature(rows, 0, "unit"), 20.0, "unit_price 100/5");
  }

  // B: feature-level missing fill, fixed and mean, when a source is missing.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"f","op":"difference","source":["x","y"],"missing":{"kind":"fixed","value":-1.0}},)"
        R"({"name":"g","op":"ratio","source":["x","y"],"missing":{"kind":"mean","trainingMean":7.0}}])",
        R"(["f","g"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"x", engine::CellValue(std::monostate{})}, {"y", engine::CellValue(3.0)}})});
    expectNear(requireFeature(rows, 0, "f"), -1.0, "fixed missing fill");
    expectNear(requireFeature(rows, 0, "g"), 7.0, "mean missing fill");
  }

  // C: divisor zero -> missing policy fills; reject policy throws.
  {
    const auto missing = parseContinuousSchema(
        R"([{"name":"zm","op":"ratio","source":["n","d"],"denominator":{"zero":"missing"},"missing":{"kind":"fixed","value":-99.0}}])",
        R"(["zm"])");
    const auto rows = engine::FeatureEngine(missing, emptyVocabs).compute(
        {makeRow({{"n", engine::CellValue(1.0)}, {"d", engine::CellValue(0.0)}})});
    expectNear(requireFeature(rows, 0, "zm"), -99.0, "zero divisor missing fill");

    const auto reject = parseContinuousSchema(
        R"([{"name":"zr","op":"ratio","source":["n","d"],"denominator":{"zero":"reject"}}])",
        R"(["zr"])");
    expectEngineCode(reject,
                      makeRow({{"n", engine::CellValue(1.0)}, {"d", engine::CellValue(0.0)}}),
                      TabularErrorCode::FeatureInvalid, "zero divisor reject");
  }

  // D: negative divisor rejected by policy; allow proceeds.
  {
    const auto reject = parseContinuousSchema(
        R"([{"name":"nr","op":"ratio","source":["n","d"],"denominator":{"negative":"reject"}}])",
        R"(["nr"])");
    expectEngineCode(reject,
                     makeRow({{"n", engine::CellValue(1.0)}, {"d", engine::CellValue(-2.0)}}),
                     TabularErrorCode::FeatureInvalid, "negative divisor reject");

    const auto allow = parseContinuousSchema(
        R"([{"name":"na","op":"ratio","source":["n","d"],"denominator":{"negative":"allow"}}])",
        R"(["na"])");
    const auto rows = engine::FeatureEngine(allow, emptyVocabs).compute(
        {makeRow({{"n", engine::CellValue(6.0)}, {"d", engine::CellValue(-2.0)}})});
    expectNear(requireFeature(rows, 0, "na"), -3.0, "negative divisor allowed");
  }

  // E: typed cells: boolean / non-numeric string mismatch; numeric string parses;
  // blank string is missing and fills.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"b","op":"raw","source":["b"]},)"
        R"({"name":"s","op":"raw","source":["s"]},)"
        R"({"name":"n","op":"raw","source":["n"]},)"
        R"({"name":"w","op":"raw","source":["w"],"missing":{"kind":"fixed","value":0.0}}])",
        R"(["b","s","n","w"])");
    expectEngineCode(schema, makeRow({{"b", engine::CellValue(true)}}),
                     TabularErrorCode::SchemaTypeMismatch, "boolean cell mismatch");
    expectEngineCode(schema, makeRow({{"s", engine::CellValue(std::string("abc"))}}),
                     TabularErrorCode::SchemaTypeMismatch, "non-numeric string mismatch");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"n", engine::CellValue(std::string("3.5"))},
                  {"w", engine::CellValue(std::string("   "))}})});
    expectNear(requireFeature(rows, 0, "n"), 3.5, "numeric string parses");
    expectNear(requireFeature(rows, 0, "w"), 0.0, "blank string fills");
  }

  // F: ordered transform pipeline: clip / standard / minmax / log1p and a chain.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"c","op":"raw","source":["c"],"transform":[{"kind":"clip","min":0,"max":1}]},)"
        R"({"name":"s","op":"raw","source":["s"],"transform":[{"kind":"standard","mean":10,"std":2}]},)"
        R"({"name":"m","op":"raw","source":["m"],"transform":[{"kind":"minmax","min":0,"max":10}]},)"
        R"({"name":"l","op":"raw","source":["l"],"transform":[{"kind":"log1p","onInvalid":"reject"}]},)"
        R"({"name":"x","op":"raw","source":["x"],"transform":[{"kind":"standard","mean":10,"std":2},{"kind":"clip","min":0,"max":100}]}])",
        R"(["c","s","m","l","x"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"c", engine::CellValue(5.0)}, {"s", engine::CellValue(14.0)},
                  {"m", engine::CellValue(7.0)}, {"l", engine::CellValue(2.0)},
                  {"x", engine::CellValue(14.0)}})});
    expectNear(requireFeature(rows, 0, "c"), 1.0, "clip upper bound");
    expectNear(requireFeature(rows, 0, "s"), 2.0, "standardize");
    expectNear(requireFeature(rows, 0, "m"), 0.7, "minmax scale");
    expectNear(requireFeature(rows, 0, "l"), std::log1p(2.0), "log1p");
    expectNear(requireFeature(rows, 0, "x"), 2.0, "standard then clip");
  }

  // G: log1p domain invalid: missing routes to the second MissingSpec fill; reject throws.
  {
    const auto missing = parseContinuousSchema(
        R"([{"name":"l","op":"raw","source":["l"],"transform":[{"kind":"log1p","onInvalid":"missing"}],"missing":{"kind":"fixed","value":-1.0}}])",
        R"(["l"])");
    const auto rows = engine::FeatureEngine(missing, emptyVocabs).compute(
        {makeRow({{"l", engine::CellValue(-2.0)}})});
    expectNear(requireFeature(rows, 0, "l"), -1.0, "log1p missing fills");

    const auto reject = parseContinuousSchema(
        R"([{"name":"l","op":"raw","source":["l"],"transform":[{"kind":"log1p","onInvalid":"reject"}]}])",
        R"(["l"])");
    expectEngineCode(reject, makeRow({{"l", engine::CellValue(-1.0)}}),
                     TabularErrorCode::FeatureInvalid, "log1p reject domain");
  }

  // H: categorical vocab lookup: known index, unknownId, missingId and type mismatch.
  // The feature name differs from the source column: the FeatureRow key is the
  // feature name only; the raw source column is read but never written back.
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}],"categorical":[{"name":"region_id","source":"region","vocab":"vocab/region.json","unknownId":99,"missingId":-1}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",2],"columns":["f0","region_id"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const auto vocabRoot =
        assets::parseJson(R"({"values":["region_a","region_b"]})", "vocab/region.json");
    std::unordered_map<std::string, engine::VocabLookup> vocabs;
    vocabs.emplace("region_id", engine::VocabLookup::parse(vocabRoot));

    const auto rows = engine::FeatureEngine(schema, vocabs).compute({
        makeRow({{"f0", engine::CellValue(1.0)}, {"region", engine::CellValue(std::string("region_a"))}}),
        makeRow({{"f0", engine::CellValue(2.0)}, {"region", engine::CellValue(std::string("region_b"))}}),
        makeRow({{"f0", engine::CellValue(3.0)}, {"region", engine::CellValue(std::string("unknown_x"))}}),
        makeRow({{"f0", engine::CellValue(4.0)}, {"region", engine::CellValue(std::monostate{})}}),
        makeRow({{"f0", engine::CellValue(5.0)}, {"region", engine::CellValue(std::string("   "))}}),
    });
    expectNear(requireFeature(rows, 0, "region_id"), 0.0, "known region_a");
    expectNear(requireFeature(rows, 1, "region_id"), 1.0, "known region_b");
    expectNear(requireFeature(rows, 2, "region_id"), 99.0, "unknown region");
    expectNear(requireFeature(rows, 3, "region_id"), -1.0, "null region missing");
    expectNear(requireFeature(rows, 4, "region_id"), -1.0, "blank region missing");
    ++checks;
    if (rows.has(0, "region")) {
      recordFailure("categorical source", "raw source column written back as a matrix slot");
    }

    const engine::RawRow bad =
        makeRow({{"f0", engine::CellValue(1.0)}, {"region", engine::CellValue(5.0)}});
    try {
      engine::FeatureEngine(schema, vocabs).compute({bad});
      recordFailure("categorical number", "did not throw");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::SchemaTypeMismatch, "categorical number");
    }
  }
}

static void expectOrder(const std::vector<std::string>& actual,
                        std::initializer_list<const char*> expected, const std::string& label) {
  ++checks;
  if (actual.size() != expected.size()) {
    recordFailure(label, "order size mismatch");
    return;
  }
  size_t i = 0;
  for (const char* name : expected) {
    if (actual[i] != name) { recordFailure(label, "order: " + actual[i] + " != " + name); }
    ++i;
  }
}

static void dagChecks() {
  // A: new `inputs` syntax parses; the order is topological and independent of
  // declaration order (net_debt/ratio are declared before their dependencies).
  // Tie-break among ready nodes follows declaration order: debt, cash, net_debt,
  // ratio.
  const auto schema = parseContinuousSchema(
      R"([
        {"name":"net_debt","op":"difference","inputs":[{"kind":"feature","name":"debt"},{"kind":"feature","name":"cash"}]},
        {"name":"ratio","op":"ratio","inputs":[{"kind":"feature","name":"net_debt"},{"kind":"feature","name":"cash"}]},
        {"name":"debt","op":"raw","inputs":[{"kind":"column","name":"debt"}]},
        {"name":"cash","op":"raw","inputs":[{"kind":"column","name":"cash"}]}
      ])",
      R"(["net_debt","ratio"])");
  expectOrder(schema.executionOrder, {"debt", "cash", "net_debt", "ratio"}, "dag topological order");

  // The engine evaluates feature references in that order: net_debt = debt - cash,
  // ratio = net_debt / cash. debt=100, cash=20 -> net_debt=80, ratio=4.
  const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
      {makeRow({{"debt", engine::CellValue(100.0)}, {"cash", engine::CellValue(20.0)}})});
  expectNear(requireFeature(rows, 0, "net_debt"), 80.0, "feature-reference difference");
  expectNear(requireFeature(rows, 0, "ratio"), 4.0, "feature-reference ratio");

  // B: legacy `source` syntax stays compatible and still yields an order.
  const auto legacy = parseContinuousSchema(
      R"([{"name":"f0","op":"raw","source":["f0"]}])", R"(["f0"])");
  expectOrder(legacy.executionOrder, {"f0"}, "legacy source order");

  // C: dangling feature reference.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f","op":"difference","inputs":[{"kind":"feature","name":"ghost"},{"kind":"column","name":"x"}]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "dangling feature reference");

  // D: self reference.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f","op":"difference","inputs":[{"kind":"feature","name":"f"},{"kind":"column","name":"x"}]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::FeatureDependencyCycle, "self reference");

  // E: cycle (a depends on b, b on c, c on a); the message carries the concrete
  // back-edge path a -> c -> b -> a.
  {
    const char* cycle =
        R"({"task":"classification","features":{"continuous":[
          {"name":"a","op":"difference","inputs":[{"kind":"feature","name":"b"},{"kind":"column","name":"x"}]},
          {"name":"b","op":"difference","inputs":[{"kind":"feature","name":"c"},{"kind":"column","name":"x"}]},
          {"name":"c","op":"difference","inputs":[{"kind":"feature","name":"a"},{"kind":"column","name":"x"}]}
        ]},"inputs":[{"name":"input","dtype":"float32","shape":["N",3],"columns":["a","b","c"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})";
    try {
      schema::parseSchema(cycle, "schema.json");
      recordFailure("dependency cycle", "did not throw");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::FeatureDependencyCycle, "dependency cycle");
      ++checks;
      if (std::string(e.what()).find("a -> c -> b -> a") == std::string::npos) {
        recordFailure("cycle path", e.what());
      }
    }
  }

  // F: duplicate dependency rejected.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f","op":"difference","inputs":[{"kind":"column","name":"x"},{"kind":"column","name":"x"}]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "duplicate dependency");

  // G: cross-type reference (continuous -> categorical) unsupported.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f","op":"difference","inputs":[{"kind":"feature","name":"region_id"},{"kind":"column","name":"x"}]}],"categorical":[{"name":"region_id","source":"region","vocab":"v/region.json","unknownId":99,"missingId":-1}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::FeatureDependencyUnsupported, "cross-type reference");

  // H: legacy `source` and new `inputs` are mutually exclusive.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f","op":"raw","source":["f"],"inputs":[{"kind":"column","name":"f"}]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "source and inputs exclusive");

  // I: unknown reference kind rejected.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"f","op":"raw","inputs":[{"kind":"row","name":"f"}]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "unknown ref kind");

  // J: a single-row operator cannot depend on a batch-scope node (rolling).
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[
        {"name":"rm","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
        {"name":"r","op":"ratio","inputs":[{"kind":"feature","name":"rm"},{"kind":"column","name":"y"}]}
      ]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["r"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::FeatureDependencyUnsupported, "single-row depends on batch");

  // K: a batch operator cannot depend on another batch-scope node (share -> rolling).
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[
        {"name":"rm","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
        {"name":"sh","op":"share","inputs":[{"kind":"feature","name":"rm"}],"grouping":{"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"skip"}
      ]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["sh"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::FeatureDependencyUnsupported, "batch depends on batch");
}

static void timeShareChecks() {
  // time_component: civil date components for 2024-03-05 (Tuesday, ISO W10,
  // leap-year day 65; four days after the 2024-03-01 base).
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"year","op":"time_component","source":["d"],"component":"year"},
          {"name":"month","op":"time_component","source":["d"],"component":"month"},
          {"name":"quarter","op":"time_component","source":["d"],"component":"quarter"},
          {"name":"dom","op":"time_component","source":["d"],"component":"day_of_month"},
          {"name":"doy","op":"time_component","source":["d"],"component":"day_of_year"},
          {"name":"wday","op":"time_component","source":["d"],"component":"weekday"},
          {"name":"week","op":"time_component","source":["d"],"component":"week"},
          {"name":"since","op":"time_component","source":["d"],"component":"days_since","baseDate":"2024-03-01"}
        ])",
        R"(["year","month","quarter","dom","doy","wday","week","since"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"d", engine::CellValue(std::string("2024-03-05"))}})});
    expectNear(requireFeature(rows, 0, "year"), 2024.0, "year");
    expectNear(requireFeature(rows, 0, "month"), 3.0, "month");
    expectNear(requireFeature(rows, 0, "quarter"), 1.0, "quarter");
    expectNear(requireFeature(rows, 0, "dom"), 5.0, "day of month");
    expectNear(requireFeature(rows, 0, "doy"), 65.0, "day of year");
    expectNear(requireFeature(rows, 0, "wday"), 2.0, "weekday Tuesday");
    expectNear(requireFeature(rows, 0, "week"), 10.0, "ISO week");
    expectNear(requireFeature(rows, 0, "since"), 4.0, "days since base");
  }

  // Leap year: 2024-02-29 is day 60, Thursday.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"doy","op":"time_component","source":["d"],"component":"day_of_year"}])",
        R"(["doy"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"d", engine::CellValue(std::string("2024-02-29"))}})});
    expectNear(requireFeature(rows, 0, "doy"), 60.0, "leap day of year");
  }

  // Epoch timestamp 0 resolves to 1970-01-01 (Thursday) in UTC date terms.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"wday","op":"time_component","source":["d"],"component":"weekday"}])",
        R"(["wday"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"d", engine::CellValue(0.0)}})});
    expectNear(requireFeature(rows, 0, "wday"), 4.0, "epoch Thursday");
  }

  // Invalid / non-date cells are rejected as InvalidTime.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"d","op":"time_component","source":["d"],"component":"year"}])", R"(["d"])");
    expectEngineCode(schema, makeRow({{"d", engine::CellValue(std::string("2024-02-30"))}}),
                     TabularErrorCode::InvalidTime, "impossible date");
    expectEngineCode(schema, makeRow({{"d", engine::CellValue(std::string("not-a-date"))}}),
                     TabularErrorCode::InvalidTime, "non-date string");
    expectEngineCode(schema, makeRow({{"d", engine::CellValue(true)}}),
                     TabularErrorCode::InvalidTime, "boolean date");
  }

  // share, batch scope, grouped by region: A sums to 40 (0.25 / 0.75), B sums
  // to 20 (1.0).
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"amt","op":"raw","source":["amt"]},
          {"name":"share","op":"share","source":["amt"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"skip"}
        ])",
        R"(["amt","share"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"amt", engine::CellValue(10.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"amt", engine::CellValue(30.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"amt", engine::CellValue(20.0)}, {"region", engine::CellValue(std::string("B"))}}),
    });
    expectNear(requireFeature(rows, 0, "share"), 0.25, "share A first");
    expectNear(requireFeature(rows, 1, "share"), 0.75, "share A second");
    expectNear(requireFeature(rows, 2, "share"), 1.0, "share B singleton");
  }

  // share numerator reads a single-row derived feature: ratio = debt/income,
  // then share divides each ratio by the group's ratio sum. debt=100/100 ->
  // ratio 1; 300/100 -> ratio 3; group sum 4 -> 0.25 / 0.75.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"debt","op":"raw","source":["debt"]},
          {"name":"income","op":"raw","source":["income"]},
          {"name":"ratio","op":"ratio","inputs":[{"kind":"feature","name":"debt"},{"kind":"feature","name":"income"}]},
          {"name":"share","op":"share","inputs":[{"kind":"feature","name":"ratio"}],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"skip"}
        ])",
        R"(["ratio","share"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"debt", engine::CellValue(100.0)}, {"income", engine::CellValue(100.0)},
               {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"debt", engine::CellValue(300.0)}, {"income", engine::CellValue(100.0)},
               {"region", engine::CellValue(std::string("A"))}}),
    });
    expectNear(requireFeature(rows, 0, "share"), 0.25, "share over ratio first");
    expectNear(requireFeature(rows, 1, "share"), 0.75, "share over ratio second");
  }

  // share without groupBy: whole-batch share, 10 / 40 and 30 / 40.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"amt","op":"raw","source":["amt"]},
          {"name":"share","op":"share","source":["amt"],"grouping":{"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"skip"}
        ])",
        R"(["amt","share"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"amt", engine::CellValue(10.0)}}),
      makeRow({{"amt", engine::CellValue(30.0)}}),
    });
    expectNear(requireFeature(rows, 0, "share"), 0.25, "whole-batch share first");
    expectNear(requireFeature(rows, 1, "share"), 0.75, "whole-batch share second");
  }

  // A missing numerator skips aggregation; an empty/missing group leaves the
  // share absent (missing), never folded into a virtual group.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"amt","op":"raw","source":["amt"]},
          {"name":"share","op":"share","source":["amt"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"skip"}
        ])",
        R"(["amt","share"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"amt", engine::CellValue(10.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"region", engine::CellValue(std::string("A"))}}),  // missing numerator
      makeRow({{"amt", engine::CellValue(5.0)}}),                 // missing group key
    });
    expectNear(requireFeature(rows, 0, "share"), 1.0, "only participant in group A");
    ++checks;
    if (rows.has(2, "share")) {
      recordFailure("share missing group", "missing-key row wrote a share value");
    }
  }

  // propagate: a missing participant poisons the whole group denominator; both
  // A rows stay missing, while an intact singleton group still resolves.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"amt","op":"raw","source":["amt"]},
          {"name":"share","op":"share","source":["amt"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"propagate"}
        ])",
        R"(["amt","share"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"amt", engine::CellValue(10.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"region", engine::CellValue(std::string("A"))}}),  // missing numerator
      makeRow({{"amt", engine::CellValue(20.0)}, {"region", engine::CellValue(std::string("B"))}}),
    });
    ++checks;
    if (rows.has(0, "share")) {
      recordFailure("propagate batch A0", "missing participant still wrote group A row 0");
    }
    ++checks;
    if (rows.has(1, "share")) {
      recordFailure("propagate batch A1", "missing participant still wrote group A row 1");
    }
    expectNear(requireFeature(rows, 2, "share"), 1.0, "propagate batch intact singleton");
  }

  // share prefix: denominator is the running same-group sum up to and including
  // the current row (input order when there is no time column): 10/10, 30/40,
  // 20/60.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"amt","op":"raw","source":["amt"]},
          {"name":"share","op":"share","source":["amt"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"prefix","aggregateMissing":"skip"}
        ])",
        R"(["amt","share"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"amt", engine::CellValue(10.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"amt", engine::CellValue(30.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"amt", engine::CellValue(20.0)}, {"region", engine::CellValue(std::string("A"))}}),
    });
    expectNear(requireFeature(rows, 0, "share"), 1.0, "prefix share first");
    expectNear(requireFeature(rows, 1, "share"), 0.75, "prefix share two");
    expectNear(requireFeature(rows, 2, "share"), 20.0 / 60.0, "prefix share three");
  }

  // prefix propagate: a missing earlier participant poisons the running
  // denominator for every later row; the intact first row still resolves.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"amt","op":"raw","source":["amt"]},
          {"name":"share","op":"share","source":["amt"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"prefix","aggregateMissing":"propagate"}
        ])",
        R"(["amt","share"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"amt", engine::CellValue(10.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"region", engine::CellValue(std::string("A"))}}),  // missing numerator
      makeRow({{"amt", engine::CellValue(20.0)}, {"region", engine::CellValue(std::string("A"))}}),
    });
    expectNear(requireFeature(rows, 0, "share"), 1.0, "prefix propagate first");
    ++checks;
    if (rows.has(1, "share")) {
      recordFailure("prefix propagate two", "missing earlier participant still wrote row 1");
    }
    ++checks;
    if (rows.has(2, "share")) {
      recordFailure("prefix propagate three", "missing earlier participant still wrote row 2");
    }
  }

  // share history_and_self: denominator is eligible history plus the current
  // row only; other rows from `rows` are excluded.
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"share","op":"share","source":["amt"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"history_and_self","aggregateMissing":"skip"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["share"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const engine::RawTable history = {
      makeRow({{"t", engine::CellValue(std::string("2024-01-01"))}, {"amt", engine::CellValue(100.0)},
               {"region", engine::CellValue(std::string("A"))}})};
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"t", engine::CellValue(std::string("2024-01-02"))}, {"amt", engine::CellValue(30.0)},
                  {"region", engine::CellValue(std::string("A"))}}),
         makeRow({{"t", engine::CellValue(std::string("2024-01-03"))}, {"amt", engine::CellValue(20.0)},
                  {"region", engine::CellValue(std::string("A"))}})},
        &history);
    expectNear(requireFeature(rows, 0, "share"), 30.0 / 130.0, "history_and_self share first");
    expectNear(requireFeature(rows, 1, "share"), 20.0 / 120.0, "history_and_self share second");
  }

  // history_and_self propagate: a missing history participant poisons the
  // eligible denominator for every current row.
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"share","op":"share","source":["amt"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"history_and_self","aggregateMissing":"propagate"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["share"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const engine::RawTable history = {
      makeRow({{"t", engine::CellValue(std::string("2024-01-01"))},
               {"region", engine::CellValue(std::string("A"))}})};  // missing numerator
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"t", engine::CellValue(std::string("2024-01-02"))}, {"amt", engine::CellValue(30.0)},
                  {"region", engine::CellValue(std::string("A"))}}),
         makeRow({{"t", engine::CellValue(std::string("2024-01-03"))}, {"amt", engine::CellValue(20.0)},
                  {"region", engine::CellValue(std::string("A"))}})},
        &history);
    ++checks;
    if (rows.has(0, "share")) {
      recordFailure("history propagate first", "missing history participant still wrote row 0");
    }
    ++checks;
    if (rows.has(1, "share")) {
      recordFailure("history propagate second", "missing history participant still wrote row 1");
    }
  }

  // aggregateMissing accepts skip|propagate; any other value is rejected.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"share","op":"share","source":["amt"],"grouping":{"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"median"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["share"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "aggregateMissing unknown policy");

  // Missing grouping spec / missingGroupPolicy / unknown aggregate rejected.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"share","op":"share","source":["amt"],"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"skip"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["share"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "share missing grouping");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"share","op":"share","source":["amt"],"grouping":{},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"skip"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["share"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "share missing group policy");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"share","op":"share","source":["amt"],"grouping":{"missingGroupPolicy":"missing"},"denominatorAggregate":"median","scope":"batch","aggregateMissing":"skip"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["share"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "unknown share aggregate");

  // days_since requires a baseDate; unknown component rejected.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"d","op":"time_component","source":["d"],"component":"days_since"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["d"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "days_since missing baseDate");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"d","op":"time_component","source":["d"],"component":"era"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["d"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "unknown time component");
}

static void windowChecks() {
  // rolling_mean over the whole batch, rows window size 3, current row included.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"m","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}}])",
        R"(["m"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(10.0)}}),
      makeRow({{"x", engine::CellValue(20.0)}}),
      makeRow({{"x", engine::CellValue(30.0)}}),
      makeRow({{"x", engine::CellValue(40.0)}}),
    });
    expectNear(requireFeature(rows, 0, "m"), 10.0, "rolling mean first");
    expectNear(requireFeature(rows, 1, "m"), 15.0, "rolling mean two");
    expectNear(requireFeature(rows, 2, "m"), 20.0, "rolling mean three");
    expectNear(requireFeature(rows, 3, "m"), 30.0, "rolling mean four");
  }

  // rolling_min / rolling_max over the same sequence.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"lo","op":"rolling_min","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
          {"name":"hi","op":"rolling_max","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}}
        ])",
        R"(["lo","hi"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(10.0)}}),
      makeRow({{"x", engine::CellValue(20.0)}}),
      makeRow({{"x", engine::CellValue(30.0)}}),
      makeRow({{"x", engine::CellValue(40.0)}}),
    });
    expectNear(requireFeature(rows, 0, "lo"), 10.0, "rolling min first");
    expectNear(requireFeature(rows, 1, "lo"), 10.0, "rolling min two");
    expectNear(requireFeature(rows, 2, "lo"), 10.0, "rolling min three");
    expectNear(requireFeature(rows, 3, "lo"), 20.0, "rolling min four");
    expectNear(requireFeature(rows, 0, "hi"), 10.0, "rolling max first");
    expectNear(requireFeature(rows, 1, "hi"), 20.0, "rolling max two");
    expectNear(requireFeature(rows, 2, "hi"), 30.0, "rolling max three");
    expectNear(requireFeature(rows, 3, "hi"), 40.0, "rolling max four");
  }

  // rolling_variance: population divides by n; sample by n-1 (one sample is
  // insufficient under sample mode). rolling_std is the square root of the same
  // variance under the matching mode.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"vp","op":"rolling_variance","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"},"varianceMode":"population"},
          {"name":"vs","op":"rolling_variance","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":2,"insufficient":"missing"},"varianceMode":"sample"},
          {"name":"sp","op":"rolling_std","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"},"varianceMode":"population"},
          {"name":"ss","op":"rolling_std","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":2,"insufficient":"missing"},"varianceMode":"sample"}
        ])",
        R"(["vp","vs","sp","ss"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(10.0)}}),
      makeRow({{"x", engine::CellValue(20.0)}}),
      makeRow({{"x", engine::CellValue(30.0)}}),
      makeRow({{"x", engine::CellValue(40.0)}}),
    });
    expectNear(requireFeature(rows, 0, "vp"), 0.0, "population variance singleton");
    expectNear(requireFeature(rows, 1, "vp"), 25.0, "population variance two");
    expectNear(requireFeature(rows, 2, "vp"), 200.0 / 3.0, "population variance three");
    expectNear(requireFeature(rows, 3, "vp"), 200.0 / 3.0, "population variance four");
    ++checks;
    if (rows.has(0, "vs")) {
      recordFailure("sample variance singleton", "sample mode wrote a one-sample variance");
    }
    expectNear(requireFeature(rows, 1, "vs"), 50.0, "sample variance two");
    expectNear(requireFeature(rows, 2, "vs"), 100.0, "sample variance three");
    expectNear(requireFeature(rows, 3, "vs"), 100.0, "sample variance four");
    expectNear(requireFeature(rows, 1, "sp"), 5.0, "population std two");
    expectNear(requireFeature(rows, 2, "sp"), std::sqrt(200.0 / 3.0), "population std three");
    expectNear(requireFeature(rows, 1, "ss"), std::sqrt(50.0), "sample std two");
    expectNear(requireFeature(rows, 2, "ss"), 10.0, "sample std three");
  }

  // Stable variance (§11.2): large, near-equal values must not lose precision
  // to the E[X²] − E[X]² cancellation. [1e9+1, +2, +3] has population variance
  // 2/3 and sample variance 1.0 regardless of the large offset.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"vp","op":"rolling_variance","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"},"varianceMode":"population"},
          {"name":"vs","op":"rolling_variance","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":2,"insufficient":"missing"},"varianceMode":"sample"}
        ])",
        R"(["vp","vs"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(1000000001.0)}}),
      makeRow({{"x", engine::CellValue(1000000002.0)}}),
      makeRow({{"x", engine::CellValue(1000000003.0)}}),
    });
    expectNear(requireFeature(rows, 2, "vp"), 2.0 / 3.0, "large-offset population variance");
    expectNear(requireFeature(rows, 2, "vs"), 1.0, "large-offset sample variance");
  }

  // Sliding eviction: window size 3 over [5,1,8,2,9]; the oldest sample leaves
  // and the monotonic deques drop its stale head. k3 window [1,8,2], k4 [8,2,9].
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"m","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
          {"name":"lo","op":"rolling_min","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
          {"name":"hi","op":"rolling_max","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}}
        ])",
        R"(["m","lo","hi"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(5.0)}}),
      makeRow({{"x", engine::CellValue(1.0)}}),
      makeRow({{"x", engine::CellValue(8.0)}}),
      makeRow({{"x", engine::CellValue(2.0)}}),
      makeRow({{"x", engine::CellValue(9.0)}}),
    });
    expectNear(requireFeature(rows, 3, "m"), 11.0 / 3.0, "sliding mean k3");
    expectNear(requireFeature(rows, 3, "lo"), 1.0, "sliding min k3");
    expectNear(requireFeature(rows, 3, "hi"), 8.0, "sliding max k3");
    expectNear(requireFeature(rows, 4, "m"), 19.0 / 3.0, "sliding mean k4");
    expectNear(requireFeature(rows, 4, "lo"), 2.0, "sliding min k4");
    expectNear(requireFeature(rows, 4, "hi"), 9.0, "sliding max k4");
  }

  // Grouped rolling_mean: group A rows 10, 30; group B row 20, window size 2.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"m","op":"rolling_mean","source":["x"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":2,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}}])",
        R"(["m"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(10.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"x", engine::CellValue(30.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"x", engine::CellValue(20.0)}, {"region", engine::CellValue(std::string("B"))}}),
    });
    expectNear(requireFeature(rows, 0, "m"), 10.0, "group A first");
    expectNear(requireFeature(rows, 1, "m"), 20.0, "group A second");
    expectNear(requireFeature(rows, 2, "m"), 20.0, "group B singleton");
  }

  // Duration window: trailing 7-day interval ending 03-10, leftOrd = 03-03.
  // 03-02 (8d, 20) precedes the left boundary; 03-03 (5) is the left boundary;
  // 03-04 (10) is interior; 03-10 (40) is the target day. The three closed
  // modes differ only on the two boundary points:
  //   both [03-03, 03-10] -> {5, 10, 40}; right (03-03, 03-10] -> {10, 40};
  //   left [03-03, 03-10) -> {5, 10} (current row excluded by includeCurrent).
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","timeColumn":"t","features":{"continuous":[
          {"name":"b","op":"rolling_mean","source":["amt"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"duration","value":7,"unit":"day","direction":"trailing","closed":"both","includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
          {"name":"r","op":"rolling_mean","source":["amt"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"duration","value":7,"unit":"day","direction":"trailing","closed":"right","includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
          {"name":"l","op":"rolling_mean","source":["amt"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"duration","value":7,"unit":"day","direction":"trailing","closed":"left","includeCurrent":false,"minPeriods":1,"insufficient":"missing"}}
        ]},"inputs":[{"name":"i","dtype":"float32","shape":["N",3],"columns":["b","r","l"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-03-02"))}, {"amt", engine::CellValue(20.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-03"))}, {"amt", engine::CellValue(5.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-04"))}, {"amt", engine::CellValue(10.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-10"))}, {"amt", engine::CellValue(40.0)}}),
    });
    expectNear(requireFeature(rows, 3, "b"), 55.0 / 3.0, "duration both boundary mean");
    expectNear(requireFeature(rows, 3, "r"), 25.0, "duration right excludes left boundary");
    expectNear(requireFeature(rows, 3, "l"), 7.5, "duration left includes left boundary, excludes target");
  }

  // cumsum: includeCurrent=true accumulates the current row; false outputs the
  // running sum before it.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"none"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}},
          {"name":"pc","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"none"},"includeCurrent":false,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}
        ])",
        R"(["cs","pc"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(10.0)}}),
      makeRow({{"x", engine::CellValue(20.0)}}),
      makeRow({{"x", engine::CellValue(30.0)}}),
    });
    expectNear(requireFeature(rows, 0, "cs"), 10.0, "cumsum first");
    expectNear(requireFeature(rows, 1, "cs"), 30.0, "cumsum two");
    expectNear(requireFeature(rows, 2, "cs"), 60.0, "cumsum three");
    expectNear(requireFeature(rows, 0, "pc"), 0.0, "prefix cumsum first");
    expectNear(requireFeature(rows, 1, "pc"), 10.0, "prefix cumsum two");
    expectNear(requireFeature(rows, 2, "pc"), 30.0, "prefix cumsum three");
  }

  // cumsum month reset: the running sum clears at the month boundary. March:
  // 10 then 30; April restarts at 30 then 70.
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"month"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["cs"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-03-05"))}, {"x", engine::CellValue(10.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-15"))}, {"x", engine::CellValue(20.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-04-02"))}, {"x", engine::CellValue(30.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-04-10"))}, {"x", engine::CellValue(40.0)}}),
    });
    expectNear(requireFeature(rows, 0, "cs"), 10.0, "month reset march first");
    expectNear(requireFeature(rows, 1, "cs"), 30.0, "month reset march two");
    expectNear(requireFeature(rows, 2, "cs"), 30.0, "month reset april first");
    expectNear(requireFeature(rows, 3, "cs"), 70.0, "month reset april two");
  }

  // cumsum week reset, Monday start (ISO): 2024-01-01 Mon and 2024-01-07 Sun sit
  // in W1; 2024-01-08 Mon starts W2 and clears the running sum.
  {
    const std::string spec =
        R"([{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"week"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}])";
    const auto schema = parseCalendarSchema(spec, calendarJson("monday", 1));
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-01-01"))}, {"x", engine::CellValue(10.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-01-07"))}, {"x", engine::CellValue(20.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-01-08"))}, {"x", engine::CellValue(30.0)}}),
    });
    expectNear(requireFeature(rows, 0, "cs"), 10.0, "monday week first");
    expectNear(requireFeature(rows, 1, "cs"), 30.0, "monday week same week");
    expectNear(requireFeature(rows, 2, "cs"), 30.0, "monday week next week reset");
  }

  // cumsum week reset, Sunday start: the week runs Sunday..Saturday. 2024-01-01
  // Mon and 2024-01-06 Sat share the week opened by 2023-12-31 Sun; 2024-01-07
  // Sun opens a new week and resets.
  {
    const std::string spec =
        R"([{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"week"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}])";
    const auto schema = parseCalendarSchema(spec, calendarJson("sunday", 1));
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-01-01"))}, {"x", engine::CellValue(10.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-01-06"))}, {"x", engine::CellValue(20.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-01-07"))}, {"x", engine::CellValue(30.0)}}),
    });
    expectNear(requireFeature(rows, 0, "cs"), 10.0, "sunday week first");
    expectNear(requireFeature(rows, 1, "cs"), 30.0, "sunday week same week");
    expectNear(requireFeature(rows, 2, "cs"), 30.0, "sunday week next week reset");
  }

  // cumsum fiscal_year reset, start month April. Mar 2026 belongs to FY2025;
  // Apr 2026 opens FY2026; Mar 2027 still FY2026; Apr 2027 opens FY2027.
  {
    const std::string spec =
        R"([{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"fiscal_year"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}])";
    const auto schema = parseCalendarSchema(spec, calendarJson("monday", 4));
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2026-03-31"))}, {"x", engine::CellValue(10.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2026-04-01"))}, {"x", engine::CellValue(20.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2027-03-31"))}, {"x", engine::CellValue(30.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2027-04-01"))}, {"x", engine::CellValue(40.0)}}),
    });
    expectNear(requireFeature(rows, 0, "cs"), 10.0, "fiscal prior year tail");
    expectNear(requireFeature(rows, 1, "cs"), 20.0, "fiscal new year reset");
    expectNear(requireFeature(rows, 2, "cs"), 50.0, "fiscal same year tail");
    expectNear(requireFeature(rows, 3, "cs"), 40.0, "fiscal next year reset");
  }

  // Cross-year week identity: 2025-12-29 (Monday) belongs to the ISO week that
  // lands in 2026 W1, not a forced reset on Jan 1.
  {
    engine::CalendarDate d{2025, 12, 29, 0, 1, 0, 0};
    int weekYear = 0, weekNumber = 0;
    engine::calendarWeek(d, schema::WeekStart::Monday, weekYear, weekNumber);
    ++checks;
    if (weekYear != 2026 || weekNumber != 1) {
      recordFailure("iso week cross-year",
                    "expected 2026 W1 but got " + std::to_string(weekYear) + " W" +
                        std::to_string(weekNumber));
    }
  }

  // trend_slope on the index axis: y = 2x + b over 1,3,5,7 slopes to 2.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"sl","op":"trend_slope","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":4,"includeCurrent":true,"minPeriods":2,"insufficient":"missing"},"slopeAxis":"index"}])",
        R"(["sl"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(1.0)}}),
      makeRow({{"x", engine::CellValue(3.0)}}),
      makeRow({{"x", engine::CellValue(5.0)}}),
      makeRow({{"x", engine::CellValue(7.0)}}),
    });
    expectNear(requireFeature(rows, 3, "sl"), 2.0, "trend slope index");
  }

  // trend_slope on the day axis: dates 01-01/01-02/01-04 are unevenly spaced
  // (x = 0,1,3); the day-axis slope is 10.0, distinct from the index-axis 15.0.
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"sl","op":"trend_slope","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":4,"includeCurrent":true,"minPeriods":2,"insufficient":"missing"},"slopeAxis":"time","timeUnit":"day"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["sl"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-01-01"))}, {"x", engine::CellValue(10.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-01-02"))}, {"x", engine::CellValue(20.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-01-04"))}, {"x", engine::CellValue(40.0)}}),
    });
    expectNear(requireFeature(rows, 2, "sl"), 10.0, "trend slope day axis");
  }

  // Alternating-sign samples through a sliding eviction: [-3, 3, -3, 3], window
  // 3. The two-stack Welford queue must keep a non-negative, stable variance as
  // samples leave; k1 [-3,3] pop 9 / sample 18, k3 [3,-3,3] pop 8 / sample 12.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"vp","op":"rolling_variance","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"},"varianceMode":"population"},
          {"name":"vs","op":"rolling_variance","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":2,"insufficient":"missing"},"varianceMode":"sample"}
        ])",
        R"(["vp","vs"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(-3.0)}}),
      makeRow({{"x", engine::CellValue(3.0)}}),
      makeRow({{"x", engine::CellValue(-3.0)}}),
      makeRow({{"x", engine::CellValue(3.0)}}),
    });
    expectNear(requireFeature(rows, 1, "vp"), 9.0, "alternating pop variance k1");
    expectNear(requireFeature(rows, 1, "vs"), 18.0, "alternating sample variance k1");
    expectNear(requireFeature(rows, 3, "vp"), 8.0, "alternating pop variance k3");
    expectNear(requireFeature(rows, 3, "vs"), 12.0, "alternating sample variance k3");
    for (std::size_t r = 0; r < rows.rowCount(); ++r) {
      for (const auto& name : rows.names) {
        const double v = rows.at(r, name);
        if (name == "vp" || name == "vs") {
          ++checks;
          if (v < 0.0) recordFailure("non-negative variance", name + " < 0");
        }
      }
    }
  }

  // Missing samples interleave with present ones: the mean aggregates only the
  // non-missing window members. [10, _, 20, _, 30], window 3 -> k2 mean 15,
  // k4 mean 25.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"m","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}}])",
        R"(["m"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"x", engine::CellValue(10.0)}}),
      makeRow({{"x", engine::CellValue(std::monostate{})}}),
      makeRow({{"x", engine::CellValue(20.0)}}),
      makeRow({{"x", engine::CellValue(std::monostate{})}}),
      makeRow({{"x", engine::CellValue(30.0)}}),
    });
    expectNear(requireFeature(rows, 2, "m"), 15.0, "mixed-missing mean k2");
    expectNear(requireFeature(rows, 4, "m"), 25.0, "mixed-missing mean k4");
  }

  // cumsum overflow: a running sum reaching infinity must reject as
  // NON_FINITE_VALUE rather than write an infinite feature.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"none"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}])",
        R"(["cs"])");
    try {
      engine::FeatureEngine(schema, emptyVocabs).compute({
        makeRow({{"x", engine::CellValue(1e308)}}),
        makeRow({{"x", engine::CellValue(1e308)}}),
      });
      recordFailure("cumsum overflow", "did not throw");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::NonFiniteValue, "cumsum overflow");
    }
  }

  // Load-time rejections: invalid window size / minPeriods, missing grouping,
  // deferred time axis, deferred cumsum reset period, missing cumsum spec.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"m","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":0,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["m"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "window size zero");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"m","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":5,"insufficient":"missing"}}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["m"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "minPeriods above size");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"m","op":"rolling_mean","source":["x"],"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["m"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "rolling missing grouping");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"sl","op":"trend_slope","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":4,"includeCurrent":true,"minPeriods":2,"insufficient":"missing"},"slopeAxis":"time","timeUnit":"day"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["sl"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::MissingTimeColumn, "trend time axis requires timeColumn");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"month"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["cs"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::MissingTimeColumn, "cumsum period reset requires timeColumn");
  expectSchemaCode(
      R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"week"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["cs"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "cumsum week reset requires calendar");
  expectSchemaCode(
      R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"fiscal_year"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["cs"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "cumsum fiscal_year reset requires calendar");
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"none"},"includeCurrent":true,"missingBehavior":"skip_continue"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["cs"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "cumsum missing spec");

  // Calendar policy load-time validation.
  expectCalendarCode(
      R"({"timezone":"PST","dateFormat":"ISO","timestampUnit":"millisecond","weekStartsOn":"monday","fiscalYearStartMonth":1,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})",
      "calendar timezone abbreviation rejected");
  expectCalendarCode(
      R"({"timezone":"UTC-8","dateFormat":"ISO","timestampUnit":"millisecond","weekStartsOn":"monday","fiscalYearStartMonth":1,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})",
      "calendar fixed-offset rejected");
  expectCalendarCode(
      R"({"timezone":"America/Los_Angeles","dateFormat":"ISO","timestampUnit":"millisecond","weekStartsOn":"monday","fiscalYearStartMonth":13,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})",
      "calendar fiscal month above 12");
  expectCalendarCode(
      R"({"timezone":"America/Los_Angeles","dateFormat":"ISO","timestampUnit":"millisecond","weekStartsOn":"monday","fiscalYearStartMonth":0,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})",
      "calendar fiscal month below 1");
  expectCalendarCode(
      R"({"timezone":"America/Los_Angeles","dateFormat":"ISO","timestampUnit":"hour","weekStartsOn":"monday","fiscalYearStartMonth":1,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})",
      "calendar timestamp unit invalid");
  expectCalendarCode(
      R"({"timezone":"America/Los_Angeles","dateFormat":"ISO","timestampUnit":"millisecond","weekStartsOn":"tuesday","fiscalYearStartMonth":1,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})",
      "calendar week start invalid");
  expectCalendarCode(
      R"({"timezone":"America/Los_Angeles","dateFormat":"ISO","timestampUnit":"millisecond","weekStartsOn":"monday","fiscalYearStartMonth":1,"leapDayPolicy":"first","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})",
      "calendar leap policy invalid");
  expectCalendarCode(
      R"({"timezone":"America/Los_Angeles","dateFormat":"ISO","timestampUnit":"millisecond","weekStartsOn":"monday","fiscalYearStartMonth":1,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"earlier","nonexistentTimePolicy":"reject"})",
      "calendar ambiguous policy must reject");
  expectCalendarCode(
      R"({"timezone":"America/Los_Angeles","dateFormat":"ISO","timestampUnit":"millisecond","fiscalYearStartMonth":1,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})",
      "calendar week start required");

  // insufficient=reject: a window below minPeriods throws WindowSpecInvalid.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"m","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":3,"insufficient":"reject"}}])",
        R"(["m"])");
    expectEngineCode(schema, makeRow({{"x", engine::CellValue(10.0)}}),
                     TabularErrorCode::WindowSpecInvalid, "window below minPeriods reject");
  }
}

static schema::TabularSchema parsePeriodSchema(const std::string& continuous) {
  std::string json =
      "{\"task\":\"classification\",\"timeColumn\":\"t\",\"features\":{\"continuous\":" + continuous +
      "},\"inputs\":[{\"name\":\"input\",\"dtype\":\"float32\",\"shape\":[\"N\",1],\"columns\":[\"g\"]}],"
      "\"output\":{\"task\":\"classification\",\"name\":\"p\",\"dtype\":\"float32\",\"kind\":"
      "\"probabilities\",\"activation\":\"identity\",\"labels\":[\"否\",\"是\"]}}";
  return schema::parseSchema(json, "schema.json");
}

static void periodChecks() {
  // mom: prior-calendar-month match. 2024-03-15 references 2024-02-15 (100);
  // the February row has no January candidate and routes to missing.
  {
    const auto schema = parsePeriodSchema(
        R"([{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-02-15"))}, {"amt", engine::CellValue(100.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-15"))}, {"amt", engine::CellValue(120.0)}}),
    });
    ++checks;
    if (rows.has(0, "g")) {
      recordFailure("mom missing reference", "prior-month-less row wrote a growth value");
    }
    expectNear(requireFeature(rows, 1, "g"), 0.2, "mom growth");
  }

  // yoy: prior-calendar-year match. 2024-05-10 references 2023-05-10 (200).
  {
    const auto schema = parsePeriodSchema(
        R"([{"name":"g","op":"yoy","source":["amt"],"period":"year","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2023-05-10"))}, {"amt", engine::CellValue(200.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-05-10"))}, {"amt", engine::CellValue(240.0)}}),
    });
    expectNear(requireFeature(rows, 1, "g"), 0.2, "yoy growth");
  }

  // Grouped yoy: group A references 100, group B references 200; aggregate is mean.
  {
    const auto schema = parsePeriodSchema(
        R"([{"name":"g","op":"yoy","source":["amt"],"period":"year","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"aggregate":"mean","onMultiple":"aggregate"},"missingPeriod":"missing"}])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2023-05-10"))}, {"amt", engine::CellValue(100.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"t", engine::CellValue(std::string("2023-05-11"))}, {"amt", engine::CellValue(200.0)}, {"region", engine::CellValue(std::string("B"))}}),
      makeRow({{"t", engine::CellValue(std::string("2024-05-10"))}, {"amt", engine::CellValue(120.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"t", engine::CellValue(std::string("2024-05-11"))}, {"amt", engine::CellValue(260.0)}, {"region", engine::CellValue(std::string("B"))}}),
    });
    expectNear(requireFeature(rows, 2, "g"), 0.2, "group A yoy");
    expectNear(requireFeature(rows, 3, "g"), 0.3, "group B yoy");
  }

  // propagate: a missing matched participant taints the reference to missing;
  // the February second row has no amt, so the March growth is unavailable.
  {
    const auto schema = parsePeriodSchema(
        R"([{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing","aggregateMissing":"propagate"}])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-02-15"))}, {"amt", engine::CellValue(100.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-02-20"))}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-15"))}, {"amt", engine::CellValue(120.0)}}),
    });
    ++checks;
    if (rows.has(2, "g")) {
      recordFailure("mom propagate pollution", "tainted reference wrote a growth value");
    }
  }

  // skip (default): the missing participant is excluded; reference = 100, growth 0.2.
  {
    const auto schema = parsePeriodSchema(
        R"([{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing","aggregateMissing":"skip"}])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-02-15"))}, {"amt", engine::CellValue(100.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-02-20"))}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-15"))}, {"amt", engine::CellValue(120.0)}}),
    });
    expectNear(requireFeature(rows, 2, "g"), 0.2, "mom skip growth");
  }

  // propagate + missingPeriod=reject: a matched-but-unavailable reference routes to
  // missing and does not trigger reject; reject fires only when no record matched.
  {
    const auto schema = parsePeriodSchema(
        R"([{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"reject","aggregateMissing":"propagate"}])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-02-15"))}, {"amt", engine::CellValue(100.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-02-20"))}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-15"))}, {"amt", engine::CellValue(120.0)}}),
    });
    ++checks;
    if (rows.has(2, "g")) {
      recordFailure("mom propagate reject guard", "tainted reference wrote a growth value");
    }
  }

  // aggregateMissing accepts skip|propagate; any other value is rejected.
  expectSchemaCode(
      R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing","aggregateMissing":"median"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["g"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "period aggregateMissing unknown policy");

  // Reject: period operator without a timeColumn throws MissingTimeColumn.
  expectSchemaCode(
      R"({"task":"classification","features":{"continuous":[{"name":"g","op":"yoy","source":["amt"],"period":"year","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["g"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::MissingTimeColumn, "period missing timeColumn");

  // nearest alignment: within 7 days, only the closest past candidate is the
  // reference. 03-10 (5d, 80) wins over 03-05 (10d, 60) and 02-20 (24d, 100);
  // reference 80, growth on 120 = (120-80)/80 = 0.5.
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"nearest","nearestWithin":{"value":7,"unit":"day"}},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["g"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-03-05"))}, {"amt", engine::CellValue(60.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-10"))}, {"amt", engine::CellValue(80.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-02-20"))}, {"amt", engine::CellValue(100.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-15"))}, {"amt", engine::CellValue(120.0)}}),
    });
    expectNear(requireFeature(rows, 3, "g"), 0.5, "nearest reference growth");
  }

  // nearest with future-row access: the 03-18 candidate (3d ahead, 90) is closer
  // than the 03-10 past candidate (5d, 80). The default past-only engine still
  // excludes the future row; enabling usesFutureRows lets nearest pick it.
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"nearest","nearestWithin":{"value":7,"unit":"day"}},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["g"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const std::vector<engine::RawRow> rows = {
      makeRow({{"t", engine::CellValue(std::string("2024-03-05"))}, {"amt", engine::CellValue(60.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-10"))}, {"amt", engine::CellValue(80.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-18"))}, {"amt", engine::CellValue(90.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-15"))}, {"amt", engine::CellValue(120.0)}})};
    const auto pastOnly = engine::FeatureEngine(schema, emptyVocabs).compute(rows);
    expectNear(requireFeature(pastOnly, 3, "g"), 0.5, "nearest past-only excludes future");
    const auto both = engine::FeatureEngine(schema, emptyVocabs, nullptr, true).compute(rows);
    expectNear(requireFeature(both, 3, "g"), (120.0 - 90.0) / 90.0, "nearest both picks future closest");
  }

  // Reject: nearest alignment without nearestWithin.
  expectSchemaCode(
      R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"nearest"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["g"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
      TabularErrorCode::ConfigInvalid, "nearest requires nearestWithin");

  // same_calendar_position, mom: target 03-31 has no 31st in the prior
  // February, so it clamps to the month's last day 02-29 (80); 02-28 (60)
  // does not match. reference 80, growth on 120 = 0.5.
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"same_calendar_position"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["g"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2024-02-28"))}, {"amt", engine::CellValue(60.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-02-29"))}, {"amt", engine::CellValue(80.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-31"))}, {"amt", engine::CellValue(120.0)}}),
    });
    expectNear(requireFeature(rows, 2, "g"), 0.5, "same-position month clamp growth");
  }

  // same_calendar_position, yoy: leap day 2024-02-29 maps by previous_day to
  // the prior year's 2023-02-28 (70). reference 70, growth on 140 = 1.0.
  {
    const auto schema = schema::parseSchema(
        R"({"task":"classification","timeColumn":"t","features":{"continuous":[{"name":"g","op":"yoy","source":["amt"],"period":"year","alignment":{"alignment":"same_calendar_position"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}]},"inputs":[{"name":"i","dtype":"float32","shape":["N",1],"columns":["g"]}],"output":{"task":"classification","name":"p","dtype":"float32","kind":"probabilities","activation":"identity","labels":["否","是"]}})",
        "schema.json");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"t", engine::CellValue(std::string("2023-02-28"))}, {"amt", engine::CellValue(70.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-02-29"))}, {"amt", engine::CellValue(140.0)}}),
    });
    expectNear(requireFeature(rows, 1, "g"), 1.0, "same-position leap day growth");
  }

  // Reject: onMultiple=reject with two same-period candidates.
  {
    const auto schema = parsePeriodSchema(
        R"([{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"reject"},"missingPeriod":"missing"}])");
    const auto rows = std::vector<engine::RawRow>{
      makeRow({{"t", engine::CellValue(std::string("2024-02-10"))}, {"amt", engine::CellValue(100.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-02-11"))}, {"amt", engine::CellValue(200.0)}}),
      makeRow({{"t", engine::CellValue(std::string("2024-03-10"))}, {"amt", engine::CellValue(150.0)}}),
    };
    ++checks;
    try {
      engine::FeatureEngine(schema, emptyVocabs).compute(rows);
      recordFailure("multiple candidates reject", "did not throw");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::MatchMultipleCandidates, "multiple candidates reject");
    }
  }

  // Reject: missingPeriod=reject when there is no prior-period reference.
  {
    const auto schema = parsePeriodSchema(
        R"([{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"reject"}])");
    expectEngineCode(schema, makeRow({{"t", engine::CellValue(std::string("2024-03-10"))}, {"amt", engine::CellValue(150.0)}}),
                     TabularErrorCode::FeatureInvalid, "missing period reject");
  }
}

static schema::TabularSchema parseHistorySchema(const std::string& continuous,
                                                const std::string& extraRoot = "",
                                                const std::string& columns = "[\"cs\"]") {
  std::string json =
      "{\"task\":\"classification\",\"rowKey\":\"id\"" + extraRoot + ",\"features\":{\"continuous\":" +
      continuous +
      "},\"inputs\":[{\"name\":\"input\",\"dtype\":\"float32\",\"shape\":[\"N\",1],\"columns\":" +
      columns + "}],"
      "\"output\":{\"task\":\"classification\",\"name\":\"p\",\"dtype\":\"float32\",\"kind\":"
      "\"probabilities\",\"activation\":\"identity\",\"labels\":[\"否\",\"是\"]}}";
  return schema::parseSchema(json, "schema.json");
}

static void historyChecks() {
  const std::string cumsumSpec =
      R"([{"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},)"
      R"("reset":{"period":"none"},"includeCurrent":true,"missingBehavior":"skip_continue",)"
      R"("missing":{"kind":"fixed","value":0.0}}])";

  // cumsum continues across history -> rows: history x=10, rows x=20 => 30.
  {
    const auto schema = parseHistorySchema(cumsumSpec);
    const engine::RawTable history = {
      makeRow({{"id", engine::CellValue(std::string("h1"))}, {"x", engine::CellValue(10.0)}})};
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"id", engine::CellValue(std::string("r1"))}, {"x", engine::CellValue(20.0)}})},
        &history);
    ++checks;
    if (rows.rowCount() != 1) recordFailure("history result size", "expected one row");
    expectNear(requireFeature(rows, 0, "cs"), 30.0, "cumsum across history");
  }

  // Control: the same row batch-only resets the running sum to 20.
  {
    const auto schema = parseHistorySchema(cumsumSpec);
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"id", engine::CellValue(std::string("r1"))}, {"x", engine::CellValue(20.0)}})});
    expectNear(requireFeature(rows, 0, "cs"), 20.0, "cumsum batch-only control");
  }

  // mom reference comes from the history prior-month row.
  {
    const auto schema = parseHistorySchema(
        R"([{"name":"g","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}])",
        ",\"timeColumn\":\"t\"",
        "[\"g\"]");
    const engine::RawTable history = {
      makeRow({{"id", engine::CellValue(std::string("h1"))},
               {"t", engine::CellValue(std::string("2024-02-15"))},
               {"amt", engine::CellValue(100.0)}})};
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute(
        {makeRow({{"id", engine::CellValue(std::string("r1"))},
                  {"t", engine::CellValue(std::string("2024-03-15"))},
                  {"amt", engine::CellValue(120.0)}})},
        &history);
    expectNear(requireFeature(rows, 0, "g"), 0.2, "mom reference from history");
  }

  // Duplicate rowKey inside history -> reject DUPLICATE_ROW_KEY.
  {
    const auto schema = parseHistorySchema(cumsumSpec);
    const engine::RawTable history = {
      makeRow({{"id", engine::CellValue(std::string("1"))}, {"x", engine::CellValue(10.0)}}),
      makeRow({{"id", engine::CellValue(std::string("1"))}, {"x", engine::CellValue(20.0)}})};
    const std::vector<engine::RawRow> rows = {
      makeRow({{"id", engine::CellValue(std::string("2"))}, {"x", engine::CellValue(30.0)}})};
    ++checks;
    try {
      engine::FeatureEngine(schema, emptyVocabs).compute(rows, &history);
      recordFailure("history duplicate", "did not throw");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::DuplicateRowKey, "history duplicate rowKey");
    }
  }

  // Duplicate rowKey between history and rows -> reject DUPLICATE_ROW_KEY.
  {
    const auto schema = parseHistorySchema(cumsumSpec);
    const engine::RawTable history = {
      makeRow({{"id", engine::CellValue(std::string("1"))}, {"x", engine::CellValue(10.0)}})};
    const std::vector<engine::RawRow> rows = {
      makeRow({{"id", engine::CellValue(std::string("1"))}, {"x", engine::CellValue(20.0)}})};
    ++checks;
    try {
      engine::FeatureEngine(schema, emptyVocabs).compute(rows, &history);
      recordFailure("cross duplicate", "did not throw");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::DuplicateRowKey, "cross duplicate rowKey");
    }
  }

  // Repeats inside rows are allowed (§6.7).
  {
    const auto schema = parseHistorySchema(cumsumSpec);
    const std::vector<engine::RawRow> rows = {
      makeRow({{"id", engine::CellValue(std::string("1"))}, {"x", engine::CellValue(10.0)}}),
      makeRow({{"id", engine::CellValue(std::string("1"))}, {"x", engine::CellValue(20.0)}})};
    ++checks;
    const auto out = engine::FeatureEngine(schema, emptyVocabs).compute(rows);
    if (out.rowCount() != 2) recordFailure("rows repeat size", "expected two rows");
  }
}

// Fixed-offset provider proving the engine routes absolute instants (epoch
// numbers, offset ISO datetimes) through the configured zone. This is not a
// DST-aware adapter; the real rule-backed implementation belongs to the
// platform-side provider injected at load (§5.6).
class FixedOffsetProvider : public engine::ITimezoneProvider {
 public:
  explicit FixedOffsetProvider(long long offsetSec) : offset_(offsetSec) {}
  engine::LocalCivil toLocalCivil(long long epochSec) const override {
    return utc_.toLocalCivil(epochSec + offset_);
  }
  engine::LocalTimeCandidates resolveLocalTime(const engine::CivilDateTime& local) const override {
    auto candidates = utc_.resolveLocalTime(local);
    // Wall-clock local = UTC + offset, so the instant is local - offset.
    candidates.epochSeconds[0] -= offset_;
    return candidates;
  }

 private:
  long long offset_;
  engine::UtcTimezoneProvider utc_{};
};

// Configurable reverse-lookup fake for the DST resolution matrix (§5.6 #112).
class FakeResolutionProvider : public engine::ITimezoneProvider {
 public:
  engine::LocalCivil toLocalCivil(long long epochSec) const override {
    return utc_.toLocalCivil(epochSec);
  }
  engine::LocalTimeCandidates resolveLocalTime(const engine::CivilDateTime&) const override {
    engine::LocalTimeCandidates c;
    c.resolution = resolution;
    c.count = count;
    c.epochSeconds[0] = first;
    c.epochSeconds[1] = second;
    return c;
  }

  engine::LocalTimeResolution resolution = engine::LocalTimeResolution::Unique;
  uint8_t count = 1;
  int64_t first = 0;
  int64_t second = 0;

 private:
  engine::UtcTimezoneProvider utc_{};
};

static void expectDate(const engine::CellValue& cell, const schema::CalendarSpec* cal,
                       const engine::ITimezoneProvider& tz, int y, int m, int d,
                       const std::string& label) {
  engine::CalendarDate date;
  ++checks;
  if (!engine::parseCalendarCell(cell, cal, tz, date)) {
    recordFailure(label, "resolved as missing");
    return;
  }
  if (date.year != y || date.month != m || date.day != d) {
    recordFailure(label, std::to_string(date.year) + "-" + std::to_string(date.month) + "-" +
                             std::to_string(date.day));
  }
}

static void expectRejectTime(const engine::CellValue& cell, const schema::CalendarSpec* cal,
                             const engine::ITimezoneProvider& tz, const std::string& label) {
  engine::CalendarDate date;
  ++checks;
  try {
    engine::parseCalendarCell(cell, cal, tz, date);
    recordFailure(label, "did not reject");
  } catch (const TabularException& e) {
    checkCode(e, TabularErrorCode::InvalidTime, label);
  }
}

static void futureRowsChecks() {
  auto expectUses = [](const schema::TabularSchema& s, bool expected, const std::string& label) {
    ++checks;
    if (schema::schemaUsesFutureRows(s) != expected) recordFailure(label, "uses-future flag mismatch");
  };
  auto expectAllows = [](const schema::TabularSchema& s, bool expected, const std::string& label) {
    ++checks;
    if (schema::schemaAllowsFutureRows(s) != expected) recordFailure(label, "allows-future flag mismatch");
  };

  const auto batch = parseContinuousSchema(
      R"([{"name":"sh","op":"share","source":["amt"],"grouping":{"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"skip"}])",
      R"(["sh"])");
  expectUses(batch, true, "batch share uses future rows");
  expectAllows(batch, true, "batch share accounts for future-row flag");

  const auto prefix = parseContinuousSchema(
      R"([{"name":"sh","op":"share","source":["amt"],"grouping":{"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"prefix","aggregateMissing":"skip"}])",
      R"(["sh"])");
  expectUses(prefix, false, "prefix share is past-only");
  expectAllows(prefix, false, "prefix share cannot account for future-row flag");

  const auto history = parseContinuousSchema(
      R"([{"name":"sh","op":"share","source":["amt"],"grouping":{"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"history_and_self","aggregateMissing":"skip"}])",
      R"(["sh"])");
  expectUses(history, false, "history_and_self is past-only");
  expectAllows(history, false, "history_and_self cannot account for future-row flag");

  const auto raw = parseContinuousSchema(
      R"([{"name":"x","op":"raw","source":["x"]}])", R"(["x"])");
  expectUses(raw, false, "raw only is past-only");
  expectAllows(raw, false, "raw only cannot account for future-row flag");

  const auto nearest = parseCalendarSchema(
      R"([{"name":"cs","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"nearest","nearestWithin":{"value":7,"unit":"day"}},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}])",
      calendarJson("monday", 1));
  expectUses(nearest, false, "nearest alignment is not a static future signal");
  expectAllows(nearest, true, "nearest alignment accounts for two-sided future-row flag");

  const auto period = parseCalendarSchema(
      R"([{"name":"cs","op":"mom","source":["amt"],"period":"month","alignment":{"alignment":"calendar_period"},"match":{"grouping":{"missingGroupPolicy":"missing"},"aggregate":"sum","onMultiple":"aggregate"},"missingPeriod":"missing"}])",
      calendarJson("monday", 1));
  expectUses(period, false, "calendar_period alignment is past-only");
  expectAllows(period, false, "calendar_period cannot account for future-row flag");
}

static void timezoneChecks() {
  engine::UtcTimezoneProvider utc;
  FixedOffsetProvider plusEight(28800);  // fixed +08:00 offset.

  // A plain YYYY-MM-DD string is a civil date: it skips timezone conversion.
  expectDate(engine::CellValue(std::string("2026-12-23")), nullptr, plusEight, 2026, 12, 23,
             "plain civil date keeps local date");

  // An offset-less ISO datetime is wall-clock in the zone; no instant conversion.
  expectDate(engine::CellValue(std::string("2026-12-23T23:30:00")), nullptr, plusEight,
             2026, 12, 23, "naive datetime keeps wall-clock date");

  // An epoch number is an absolute instant. With the second unit configured,
  // 1970-01-01 23:00 UTC stays 1970-01-01 under UTC but rolls to 1970-01-02
  // under +08:00.
  schema::CalendarSpec secondUnit;
  secondUnit.timestampUnit = schema::TimestampUnit::Second;
  expectDate(engine::CellValue(82800.0), &secondUnit, utc, 1970, 1, 1, "epoch UTC same day");
  expectDate(engine::CellValue(82800.0), &secondUnit, plusEight, 1970, 1, 2,
             "epoch +08 rolls forward");

  // Epoch 0 under +08:00 is 08:00 local, still on 1970-01-01.
  expectDate(engine::CellValue(0.0), nullptr, plusEight, 1970, 1, 1, "epoch zero +08 same day");

  // timestampUnit: 86400 seconds is 1970-01-02; the default millisecond unit
  // treats 86400 as 86.4 ms, still on 1970-01-01.
  expectDate(engine::CellValue(86400.0), &secondUnit, utc, 1970, 1, 2, "epoch second unit");
  expectDate(engine::CellValue(86400.0), nullptr, utc, 1970, 1, 1, "epoch ms default same day");

  // An offset-bearing ISO datetime converts as an absolute instant:
  // 1970-01-02 01:30 +08:00 = 1970-01-01 17:30 UTC, so the UTC date drops back.
  expectDate(engine::CellValue(std::string("1970-01-02T01:30:00+08:00")), nullptr, utc,
             1970, 1, 1, "offset datetime folds to UTC date");

  // Provider injected through the FeatureEngine constructor reaches the
  // time_component resolution: 1970-01-01 23:00 UTC under +08:00 rolls to the
  // 2nd. Second unit is configured on the schema calendar.
  {
    const auto schema = parseCalendarSchema(
        R"([{"name":"cs","op":"time_component","source":["d"],"component":"day_of_month"}])",
        R"({"timezone":"America/Los_Angeles","dateFormat":"ISO","timestampUnit":"second","weekStartsOn":"monday","fiscalYearStartMonth":1,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs, &plusEight).compute(
        {makeRow({{"d", engine::CellValue(82800.0)}})});
    expectNear(requireFeature(rows, 0, "cs"), 2.0, "engine-injected provider rolls date");
  }
}

static void dstResolutionChecks() {
  // Unique candidate: accepted, reduces to the candidate's local civil date.
  {
    FakeResolutionProvider fake;
    fake.resolution = engine::LocalTimeResolution::Unique;
    fake.count = 1;
    fake.first = 0;  // epoch 0 → 1970-01-01 UTC
    engine::CalendarDate date;
    ++checks;
    if (!engine::parseCalendarCell(engine::CellValue(std::string("1970-01-01T00:00:00")),
                                  nullptr, fake, date)) {
      recordFailure("unique local time", "resolved as missing");
    } else if (date.year != 1970 || date.month != 1 || date.day != 1) {
      recordFailure("unique local time", "unexpected civil date");
    }
  }

  // Ambiguous (two candidates): rejected under the fixed reject policy.
  {
    FakeResolutionProvider fake;
    fake.resolution = engine::LocalTimeResolution::Ambiguous;
    fake.count = 2;
    fake.first = 1;
    fake.second = 2;
    engine::CalendarDate date;
    ++checks;
    try {
      engine::parseCalendarCell(engine::CellValue(std::string("2026-11-01T01:30:00")),
                                nullptr, fake, date);
      recordFailure("ambiguous local time", "did not reject");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::InvalidTime, "ambiguous local time");
    }
  }

  // Nonexistent (no candidate): rejected under the fixed reject policy.
  {
    FakeResolutionProvider fake;
    fake.resolution = engine::LocalTimeResolution::Nonexistent;
    fake.count = 0;
    engine::CalendarDate date;
    ++checks;
    try {
      engine::parseCalendarCell(engine::CellValue(std::string("2026-03-08T02:30:00")),
                                nullptr, fake, date);
      recordFailure("nonexistent local time", "did not reject");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::InvalidTime, "nonexistent local time");
    }
  }
}

static void dateFormatTemplateChecks() {
  // DD/MM/YYYY compiles and matches a strict date string.
  {
    const auto tpl = base::compileDateFormat("DD/MM/YYYY");
    ++checks;
    if (!tpl) {
      recordFailure("compile DD/MM/YYYY", "rejected");
    } else {
      int y, mo, d, h, mi, s, ms;
      if (!base::matchDateFormat(*tpl, "23/12/2026", y, mo, d, h, mi, s, ms)) {
        recordFailure("match DD/MM/YYYY", "no match");
      } else if (y != 2026 || mo != 12 || d != 23) {
        recordFailure("match DD/MM/YYYY", "wrong fields");
      }
    }
  }

  // Datetime template carries a full time group.
  {
    const auto tpl = base::compileDateFormat("YYYY-MM-DD HH:mm:ss");
    ++checks;
    if (!tpl) {
      recordFailure("compile datetime template", "rejected");
    } else {
      int y, mo, d, h, mi, s, ms;
      if (!base::matchDateFormat(*tpl, "2026-12-23 13:05:08", y, mo, d, h, mi, s, ms)) {
        recordFailure("match datetime template", "no match");
      } else if (y != 2026 || mo != 12 || d != 23 || h != 13 || mi != 5 || s != 8) {
        recordFailure("match datetime template", "wrong fields");
      }
    }
  }

  // Strict match: a trailing character must not be ignored.
  {
    const auto tpl = base::compileDateFormat("DD/MM/YYYY");
    int y, mo, d, h, mi, s, ms;
    ++checks;
    if (base::matchDateFormat(*tpl, "23/12/2026X", y, mo, d, h, mi, s, ms)) {
      recordFailure("strict trailing character", "matched trailing char");
    }
  }

  // Invalid calendar day (31 Feb) rejects through the calendar layer.
  {
    schema::CalendarSpec spec;
    spec.dateFormat = "DD/MM/YYYY";
    engine::CalendarDate date;
    ++checks;
    try {
      engine::parseCalendarCell(engine::CellValue(std::string("31/02/2026")), &spec,
                                engine::UtcTimezoneProvider{}, date);
      recordFailure("invalid calendar day", "did not reject");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::InvalidTime, "invalid calendar day");
    }
  }

  // Compile rejects: repeated field, incomplete time group, unknown token.
  const char* badTemplates[] = {"YYYY/YYYY/MM/DD", "YYYY-MM-DD HH:mm", "YYYY/MM/DD/xx"};
  for (const char* tpl : badTemplates) {
    ++checks;
    if (base::compileDateFormat(tpl)) {
      recordFailure("reject bad template", std::string(tpl));
    }
  }

  // Load-time: a template missing the year/day fields fails schema validation.
  expectCalendarCode(
      R"({"timezone":"America/Los_Angeles","dateFormat":"DD/MM","timestampUnit":"millisecond","weekStartsOn":"monday","fiscalYearStartMonth":1,"leapDayPolicy":"previous_day","ambiguousTimePolicy":"reject","nonexistentTimePolicy":"reject"})",
      "dateFormat missing year/day rejected at load");
}

static void isoDateTimeEdgeChecks() {
  engine::UtcTimezoneProvider utc;
  // Accepted: fractional seconds 1-3 digits (precision discarded), Z offset,
  // plain second-resolution time.
  expectDate(engine::CellValue(std::string("2026-12-23T13:05:08.123")), nullptr, utc, 2026, 12, 23,
             "ISO frac 3 digits");
  expectDate(engine::CellValue(std::string("2026-12-23T13:05:08.123Z")), nullptr, utc, 2026, 12, 23,
             "ISO frac 3 digits Z");
  expectDate(engine::CellValue(std::string("2026-12-23T13:05:08.12")), nullptr, utc, 2026, 12, 23,
             "ISO frac 2 digits");
  expectDate(engine::CellValue(std::string("2026-12-23T13:05:08Z")), nullptr, utc, 2026, 12, 23,
             "ISO Z offset");

  // Rejected: empty time, short time, out-of-range fields, bad offset, trailing
  // character, fractional second outside 1-3 digits.
  expectRejectTime(engine::CellValue(std::string("2026-12-23T")), nullptr, utc, "ISO empty time");
  expectRejectTime(engine::CellValue(std::string("2026-12-23T12:34")), nullptr, utc, "ISO short time");
  expectRejectTime(engine::CellValue(std::string("2026-12-23T25:05:08")), nullptr, utc,
                   "ISO hour out of range");
  expectRejectTime(engine::CellValue(std::string("2026-12-23T13:65:08")), nullptr, utc,
                   "ISO minute out of range");
  expectRejectTime(engine::CellValue(std::string("2026-12-23T13:05:08+25:00")), nullptr, utc,
                   "ISO offset hour out of range");
  expectRejectTime(engine::CellValue(std::string("2026-12-23T13:05:08+08")), nullptr, utc,
                   "ISO offset short form");
  expectRejectTime(engine::CellValue(std::string("2026-12-23T13:05:08x")), nullptr, utc,
                   "ISO trailing character");
  expectRejectTime(engine::CellValue(std::string("2026-12-23T13:05:08.1234")), nullptr, utc,
                   "ISO frac 4 digits");
  expectRejectTime(engine::CellValue(std::string("2026-12-23T13:05:08.")), nullptr, utc,
                   "ISO frac empty");

  // Civil year outside the supported range is rejected (1900..2200); the range
  // edges themselves are accepted.
  expectDate(engine::CellValue(std::string("1900-01-01")), nullptr, utc, 1900, 1, 1,
             "ISO year lower edge");
  expectDate(engine::CellValue(std::string("2200-12-31")), nullptr, utc, 2200, 12, 31,
             "ISO year upper edge");
  expectRejectTime(engine::CellValue(std::string("1899-12-31")), nullptr, utc,
                   "ISO year below range");
  expectRejectTime(engine::CellValue(std::string("2201-01-01")), nullptr, utc,
                   "ISO year above range");
  expectRejectTime(engine::CellValue(std::string("1800-01-01T10:00:00")), nullptr, utc,
                   "ISO datetime year below range");
}

static void isoStrictChecks() {
  schema::CalendarSpec spec;
  spec.dateFormat = "DD/MM/YYYY";
  FixedOffsetProvider plusEight(28800);
  // A string that looks like an ISO datetime but is malformed stays with the ISO
  // parser: it must not fall back to the dateFormat template.
  expectRejectTime(engine::CellValue(std::string("2026-13-01T10:00:00")), &spec, plusEight,
                   "bad ISO does not fall back to template");
  // A well-formed naive ISO datetime still resolves under the template spec.
  expectDate(engine::CellValue(std::string("2026-12-23T13:05:08")), &spec, plusEight, 2026, 12, 23,
             "valid ISO under template spec");
}

static void templateDateOnlyChecks() {
  // A date-only template must not go through the provider reverse lookup: even a
  // provider that rejects every local time keeps the literal civil date.
  FakeResolutionProvider rejecting;
  rejecting.resolution = engine::LocalTimeResolution::Nonexistent;
  rejecting.count = 0;

  schema::CalendarSpec dateOnly;
  dateOnly.dateFormat = "DD/MM/YYYY";
  expectDate(engine::CellValue(std::string("23/12/2026")), &dateOnly, rejecting, 2026, 12, 23,
             "date-only template skips provider");

  // A datetime template does route through the provider and is rejected.
  schema::CalendarSpec dateTime;
  dateTime.dateFormat = "YYYY-MM-DD HH:mm:ss";
  expectRejectTime(engine::CellValue(std::string("2026-12-23 13:05:08")), &dateTime, rejecting,
                   "datetime template uses provider");
}

// A datetime template may carry a trailing Z / ±HH:mm[:ss]; that tail is an
// absolute instant converted through the provider. A date-only template rejects
// an offset tail.
static void templateOffsetChecks() {
  engine::UtcTimezoneProvider utc;
  schema::CalendarSpec dateTime;
  dateTime.dateFormat = "YYYY-MM-DD HH:mm:ss";

  expectDate(engine::CellValue(std::string("2026-12-23 13:05:08Z")), &dateTime, utc, 2026, 12, 23,
             "datetime template Z offset");
  // +08:00 wall time 01:05 maps to the previous day 17:05 UTC.
  expectDate(engine::CellValue(std::string("2026-12-23 01:05:08+08:00")), &dateTime, utc,
             2026, 12, 22, "datetime template +08 crosses back to UTC date");
  // Second-level offset parses and converts the same way.
  expectDate(engine::CellValue(std::string("2026-12-23 01:05:08+08:00:30")), &dateTime, utc,
             2026, 12, 22, "datetime template second-level offset");

  schema::CalendarSpec dateOnly;
  dateOnly.dateFormat = "DD/MM/YYYY";
  expectRejectTime(engine::CellValue(std::string("23/12/2026+08:00")), &dateOnly, utc,
                   "date-only template rejects offset tail");
}

// Before the first listed transition the initial type (ttinfo[0], RFC 8536)
// applies; past the last explicit transition the POSIX footer's recurring rule
// decides the offset. Reverse-lookup epochs are calibrated against system
// zoneinfo (2026f snapshot); regenerate reference values with
// scripts/gen_tz_calibration.py.
static void zonefileHistoryAndFooterChecks() {
  struct FutureOffset {
    int64_t epoch;
    int32_t offset;
    const char* label;
  };
  static const FutureOffset nyFuture[] = {
      {2147187600, -18000, "NY 2038 winter std"},   // 2038-01-15 12:00
      {2152195200, -14400, "NY 2038 spring dst"},  // 2038-03-14 12:00
      {2161612800, -14400, "NY 2038 summer dst"},  // 2038-07-01 12:00
      {2172762000, -18000, "NY 2038 fall std"},     // 2038-11-07 12:00
  };
  static const FutureOffset ldFuture[] = {
      {2147169600, 0, "London 2038 winter std"},    // 2038-01-15 12:00
      {2153386800, 3600, "London 2038 spring dst"},  // 2038-03-28 12:00
      {2161594800, 3600, "London 2038 summer dst"}, // 2038-07-01 12:00
      {2172139200, 0, "London 2038 fall std"},      // 2038-10-31 12:00
  };

  for (const base::EmbeddedZone& zone : base::kEmbeddedZones) {
    auto rule = base::parseZoneFile(
        std::string_view(reinterpret_cast<const char*>(zone.data), zone.len));
    ++checks;
    if (!rule) {
      recordFailure("parse embedded zone", zone.iana);
      continue;
    }
    // History: an epoch before the first transition uses the initial type.
    const int64_t beforeFirst = rule->transitions.front().epoch - 86400;
    ++checks;
    if (base::offsetAt(*rule, beforeFirst) != rule->initialOffsetSeconds) {
      recordFailure("history initial offset", zone.iana);
    }
    // The decoded footer must be active for the bundled zones.
    ++checks;
    if (!rule->footer.active) recordFailure("footer decoded", zone.iana);

    const FutureOffset* future = nullptr;
    size_t futureN = 0;
    if (std::string_view(zone.iana) == "America/New_York") {
      future = nyFuture;
      futureN = sizeof(nyFuture) / sizeof(nyFuture[0]);
    } else if (std::string_view(zone.iana) == "Europe/London") {
      future = ldFuture;
      futureN = sizeof(ldFuture) / sizeof(ldFuture[0]);
    }
    for (size_t i = 0; i < futureN; ++i) {
      ++checks;
      if (base::offsetAt(*rule, future[i].epoch) != future[i].offset) {
        recordFailure(future[i].label, zone.iana);
      }
    }
  }
}

// A footer token this subset cannot model (corrupted rule) must reject the blob
// instead of silently retaining the last recorded offset for future dates. The
// Jn Julian-day and bare-n day-of-year forms are now modeled; second-level
// offsets are accepted by the parser.
static void footerFailClosedChecks() {
  const base::EmbeddedZone& ny = base::kEmbeddedZones[0];
  std::string blob(reinterpret_cast<const char*>(ny.data), ny.len);
  const size_t lastNl = blob.rfind('\n');
  const size_t prevNl = blob.rfind('\n', lastNl == std::string::npos ? 0 : lastNl - 1);
  const size_t start = prevNl == std::string::npos ? 0 : prevNl + 1;

  // Jn Julian day form parses instead of fail-closed.
  std::string jn = blob;
  jn.replace(start, lastNl - start, "EST5EDT,J365/2,M11.1.0");
  ++checks;
  if (!base::parseZoneFile(std::string_view(jn))) {
    recordFailure("footer Jn form", "rejected silently");
  }

  // Bare-n day-of-year form parses; std offset carries seconds.
  std::string bare = blob;
  bare.replace(start, lastNl - start, "EST5:00:30EDT,365,M11.1.0/02:00:15");
  ++checks;
  if (!base::parseZoneFile(std::string_view(bare))) {
    recordFailure("footer day-of-year form", "rejected silently");
  }

  // Corrupted transition token after the daylight abbreviation still rejects.
  std::string corrupted = blob;
  corrupted.replace(start, lastNl - start, "EST5EDT,XX");
  ++checks;
  if (base::parseZoneFile(std::string_view(corrupted))) {
    recordFailure("footer corrupted token", "accepted silently");
  }
}

static schema::OutputBinding makeOutput(schema::Task task, schema::OutputKind kind,
                                        schema::Activation activation,
                                        std::optional<int> positive,
                                        std::vector<std::string> labels) {
  schema::OutputBinding out;
  out.task = task;
  out.name = "p";
  out.dtype = "float32";
  out.kind = kind;
  out.activation = activation;
  out.labels = std::move(labels);
  out.positiveClassIndex = positive;
  return out;
}

static void expectReaderCode(const schema::OutputBinding& output, const std::vector<float>& data,
                             const std::vector<int64_t>& shape, std::size_t expectedRows,
                             TabularErrorCode expected, std::string_view label) {
  try {
    engine::readOutputsBinding(output, data.data(), shape, expectedRows);
    recordFailure(std::string(label), "did not throw");
  } catch (const TabularException& e) {
    checkCode(e, expected, std::string(label));
  } catch (const std::exception& e) {
    recordFailure(std::string(label), std::string("unexpected std::exception: ") + e.what());
  }
}

// Batch safeguard limit: boundary admission and the +1 rejection. The limit
// itself is a placeholder pending the on-device baseline; this only pins the
// inclusive-boundary behavior of the pure-logic check.
static void batchLimitChecks() {
  const auto limit = engine::kMaxBatchRows;

  ++checks;
  if (!engine::batchWithinLimit(0)) {
    recordFailure("batch limit empty admitted", "0 rows should pass the limit check");
  }
  ++checks;
  if (!engine::batchWithinLimit(1)) {
    recordFailure("batch limit one admitted", "1 row should pass the limit check");
  }
  ++checks;
  if (!engine::batchWithinLimit(limit)) {
    recordFailure("batch limit boundary admitted", "limit rows should be admitted");
  }
  ++checks;
  if (engine::batchWithinLimit(limit + 1)) {
    recordFailure("batch limit one over rejected", "limit+1 rows should exceed the limit");
  }
  ++checks;
  if (engine::batchWithinLimit(limit * 2)) {
    recordFailure("batch limit overflow rejected", "2x limit rows should exceed the limit");
  }
  // History shares the same combined row ceiling and keeps its own independent
  // bound, which equals the predict-row limit.
  ++checks;
  if (engine::kMaxHistoryRows != engine::kMaxBatchRows) {
    recordFailure("history limit parity", "history bound should match the batch row limit");
  }
}

static schema::InputBinding makeTestBinding(std::vector<std::string> columns) {
  schema::InputBinding binding;
  binding.name = "x";
  binding.dtype = "float32";
  binding.columns = std::move(columns);
  return binding;
}

// Input-size admission (§16 budget part ①): estimated dense input bytes summed
// across bindings, with the placeholder total-cap check. The per-binding element
// product overflow branch is not exercised on the 64-bit host: a vector large
// enough to wrap size_t cannot be allocated without OOM.
static void inputLimitChecks() {
  const auto total = engine::kMaxInputElementsTotal;

  // No bindings: admitted, zero estimated bytes.
  {
    std::size_t bytes = 999;
    ++checks;
    const std::vector<schema::InputBinding> noBindings;
    if (!engine::inputWithinLimit(1000, noBindings, &bytes) || bytes != 0) {
      recordFailure("input limit empty bindings", "expected admitted with zero bytes");
    }
  }

  // Single binding normal scale: bytes = rows * cols * sizeof(float).
  {
    const std::vector<schema::InputBinding> bindings{makeTestBinding({"a", "b", "c", "d"})};
    std::size_t bytes = 0;
    ++checks;
    if (!engine::inputWithinLimit(1000, bindings, &bytes) ||
        bytes != 1000 * 4 * sizeof(float)) {
      recordFailure("input limit single binding bytes", "estimated bytes mismatch");
    }
  }

  // Two bindings: bytes summed across bindings.
  {
    const std::vector<schema::InputBinding> bindings{
        makeTestBinding({"a", "b", "c", "d"}), makeTestBinding({"e", "f", "g", "h"})};
    std::size_t bytes = 0;
    ++checks;
    if (!engine::inputWithinLimit(1000, bindings, &bytes) ||
        bytes != 2 * 1000 * 4 * sizeof(float)) {
      recordFailure("input limit multi binding bytes", "estimated bytes mismatch");
    }
  }

  // Empty-column binding contributes nothing; the other binding is estimated.
  {
    const std::vector<schema::InputBinding> bindings{makeTestBinding({}),
                                                    makeTestBinding({"a", "b", "c", "d"})};
    std::size_t bytes = 0;
    ++checks;
    if (!engine::inputWithinLimit(1000, bindings, &bytes) ||
        bytes != 1000 * 4 * sizeof(float)) {
      recordFailure("input limit empty column binding", "empty binding should be skipped");
    }
  }

  // Inclusive boundary: total elements exactly at the cap is admitted.
  {
    const std::vector<schema::InputBinding> bindings{makeTestBinding({"a"})};
    std::size_t bytes = 0;
    ++checks;
    if (!engine::inputWithinLimit(total, bindings, &bytes)) {
      recordFailure("input limit boundary admitted", "cap elements should be admitted");
    }
  }

  // One over the per-binding element cap is rejected.
  {
    const std::vector<schema::InputBinding> bindings{makeTestBinding({"a"})};
    std::size_t bytes = 0;
    ++checks;
    if (engine::inputWithinLimit(total + 1, bindings, &bytes)) {
      recordFailure("input limit one over rejected", "cap+1 elements should be rejected");
    }
  }

  // Two bindings whose summed elements exceed the cap are rejected.
  {
    const std::vector<schema::InputBinding> bindings{makeTestBinding({"a"}),
                                                     makeTestBinding({"b"})};
    const std::size_t rows = total / 2 + 1;
    std::size_t bytes = 0;
    ++checks;
    if (engine::inputWithinLimit(rows, bindings, &bytes)) {
      recordFailure("input limit summed over rejected",
                    "summed elements over cap should be rejected");
    }
  }

  // §16.4 passthrough: input elements follow the same window count part ③ charges.
  // 25 rows of L=10 hold 2 blocks, so the dense input is 2 × L × F, not the 16
  // windows `stride` arithmetic would derive — the two budget items must not
  // disagree about one model's batch.
  {
    const auto parsed = schema::parseSchema(
        R"({"task":"forecasting","timeColumn":"t","windowLength":10,"horizon":2,)"
        R"("windowing":"passthrough","stride":1,"target":"y",)"
        R"("features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},)"
        R"("inputs":[{"name":"input","dtype":"float32","shape":["N",10,1],"columns":["f0"]}],)"
        R"("output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression",)"
        R"("activation":"identity"}})",
        "schema.json");
    std::size_t bytes = 0;
    ++checks;
    if (!engine::inputWithinLimit(25, parsed, &bytes) || bytes != 2 * 10 * sizeof(float)) {
      recordFailure("input limit passthrough windows",
                    "passthrough must count T/L blocks, not stride-derived windows");
    }
  }
}

// Result-side upper bound (budget part ④): native result doubles per row.
static void resultLimitChecks() {
  // Regression: one double per row.
  {
    const auto out = makeOutput(schema::Task::Regression, schema::OutputKind::Regression,
                                schema::Activation::Identity, std::nullopt, {});
    ++checks;
    if (engine::resultDoubleWidth(out) != 1) {
      recordFailure("result width regression", "expected 1 double per row");
    }
    std::size_t bytes = 0;
    ++checks;
    if (!engine::resultWithinLimit(1000, out, &bytes) || bytes != 1000 * sizeof(double)) {
      recordFailure("result bytes regression", "estimated result bytes mismatch");
    }
  }

  // Forecasting: one double per horizon step per window.
  {
    auto out = makeOutput(schema::Task::Forecasting, schema::OutputKind::Regression,
                          schema::Activation::Identity, std::nullopt, {});
    out.horizon = 2;
    ++checks;
    if (engine::resultDoubleWidth(out) != 2) {
      recordFailure("result width forecasting", "expected H doubles per window");
    }
    std::size_t bytes = 0;
    ++checks;
    if (!engine::resultWithinLimit(1000, out, &bytes) || bytes != 1000 * 2 * sizeof(double)) {
      recordFailure("result bytes forecasting", "estimated result bytes mismatch");
    }
  }

  // Binary: two-class probability pair per row.
  {
    const auto out = makeOutput(schema::Task::Classification, schema::OutputKind::Probabilities,
                                schema::Activation::Identity, 0, {});
    ++checks;
    if (engine::resultDoubleWidth(out) != 2) {
      recordFailure("result width binary", "expected 2 doubles per row");
    }
  }

  // Multiclass: labels.size() doubles per row.
  {
    const auto out = makeOutput(schema::Task::Classification, schema::OutputKind::Probabilities,
                                schema::Activation::Softmax, std::nullopt, {"a", "b", "c"});
    ++checks;
    if (engine::resultDoubleWidth(out) != 3) {
      recordFailure("result width multiclass", "expected 3 doubles per row");
    }
    std::size_t bytes = 0;
    ++checks;
    if (!engine::resultWithinLimit(1000, out, &bytes) || bytes != 1000 * 3 * sizeof(double)) {
      recordFailure("result bytes multiclass", "estimated result bytes mismatch");
    }
  }

  // Combined budget: input floats + result doubles, summed in bytes.
  {
    schema::TabularSchema schema;
    schema.inputs.push_back(makeTestBinding({"a", "b", "c", "d"}));
    schema.output = makeOutput(schema::Task::Regression, schema::OutputKind::Regression,
                               schema::Activation::Identity, std::nullopt, {});
    std::size_t bytes = 0;
    ++checks;
    if (!engine::batchWithinBudget(1000, schema, &bytes) ||
        bytes != 1000 * 4 * sizeof(float) + 1000 * sizeof(double)) {
      recordFailure("combined budget bytes", "input+result bytes mismatch");
    }
  }

  // Result byte ceiling: a wide classifier whose doubles exceed the independent
  // part ④ cap is rejected, even though the dense input stays small. The
  // elements × sizeof(double) overflow branch is not exercised on the 64-bit host
  // (see inputLimitChecks note).
  {
    const std::size_t labels = 134218;  // 1000 rows × 134218 × 8 > 1 GiB
    const auto out = makeOutput(schema::Task::Classification, schema::OutputKind::Probabilities,
                                schema::Activation::Softmax, std::nullopt,
                                std::vector<std::string>(labels, "c"));
    std::size_t bytes = 0;
    ++checks;
    if (engine::resultWithinLimit(1000, out, &bytes)) {
      recordFailure("result cap rejected", "result bytes over the part ④ cap should be rejected");
    }
  }

  // The combined total ceiling sits above the per-part caps; a normal-scale batch
  // stays admitted and the reported bytes are input + result.
  {
    schema::TabularSchema schema;
    schema.inputs.push_back(makeTestBinding({"a"}));
    schema.output = makeOutput(schema::Task::Regression, schema::OutputKind::Regression,
                               schema::Activation::Identity, std::nullopt, {});
    std::size_t bytes = 0;
    ++checks;
    if (!engine::batchWithinBudget(1000, schema, &bytes)) {
      recordFailure("combined cap admitted", "normal-scale batch should pass the total ceiling");
    }
  }
}

// §11.4 tier framework: tier selection, limits-aware overloads and the offline
// budget back-derivation helpers. Tier caps are still placeholders pending the
// on-device baseline; this pins the wiring and the overflow/zero-edge math.
static void budgetTierChecks() {
  // Default tier sources the backward-compatible global constants.
  ++checks;
  if (engine::kDefaultLimits.maxBatchRows != engine::limitsForTier(engine::MemoryTier::Mid).maxBatchRows) {
    recordFailure("default tier", "default limits must be the mid-tier group");
  }
  ++checks;
  if (engine::kMaxBatchRows != engine::kDefaultLimits.maxBatchRows ||
      engine::kMaxStreamGroupEntries != engine::kDefaultLimits.maxStreamGroupEntries) {
    recordFailure("default limits parity", "global constants must source the default tier");
  }

  // Limits-aware row/entry overloads honor the selected tier's boundary.
  const auto& low = engine::limitsForTier(engine::MemoryTier::Low);
  ++checks;
  if (!engine::batchWithinLimit(low.maxBatchRows, low)) {
    recordFailure("tier row boundary", "tier cap rows should be admitted");
  }
  ++checks;
  if (engine::batchWithinLimit(low.maxBatchRows + 1, low)) {
    recordFailure("tier row over", "tier cap+1 should be rejected");
  }
  ++checks;
  if (!engine::streamEntryWithinLimit(low.maxStreamGroupEntries - 1, low)) {
    recordFailure("tier entry boundary", "tier entry cap-1 should admit");
  }
  ++checks;
  if (engine::streamEntryWithinLimit(low.maxStreamGroupEntries, low)) {
    recordFailure("tier entry cap", "tier entry cap should reject");
  }

  // Back-derivation: rows = budget / per-row cost; zero-cost or sub-one-row
  // budgets yield 0, and per-row overflow yields 0.
  engine::BudgetRowCoefficients perRow{10, 0, 0, 0};
  ++checks;
  if (engine::rowsFromBudget(1000, perRow) != 100) {
    recordFailure("rows from budget", "expected 100 rows for 1000B / 10B-per-row");
  }
  ++checks;
  if (engine::rowsFromBudget(5, perRow) != 0) {
    recordFailure("rows sub-one-row", "budget below one row should yield 0");
  }
  // part③ lump-sum headroom is carved out before the per-row division: 1000B
  // budget, 300B reservation, 10B-per-row leaves 70 rows.
  engine::BudgetRowCoefficients withLump{10, 0, 0, 300};
  ++checks;
  if (engine::rowsFromBudget(1000, withLump) != 70) {
    recordFailure("rows lump-sum", "expected 70 rows after the 300B reservation");
  }
  ++checks;
  if (engine::rowsFromBudget(1000, {10, 0, 0, 1000}) != 0) {
    recordFailure("rows lump-sum equals budget", "reservation consuming the budget yields 0");
  }
  ++checks;
  if (engine::rowsFromBudget(1000, {10, 0, 0, 1001}) != 0) {
    recordFailure("rows lump-sum over budget", "reservation above the budget yields 0");
  }
  ++checks;
  if (engine::rowsFromBudget(100, {0, 0, 0, 0}) != 0) {
    recordFailure("rows zero per-row", "zero per-row cost should yield 0");
  }
  ++checks;
  if (engine::rowsFromBudget(std::numeric_limits<std::size_t>::max(),
                             {std::numeric_limits<std::size_t>::max(), 1, 0, 0}) != 0) {
    recordFailure("rows overflow", "per-row overflow should yield 0");
  }

  ++checks;
  if (engine::entriesFromBudget(1000, 50) != 20) {
    recordFailure("entries from budget", "expected 20 entries for 1000B / 50B-entry");
  }
  ++checks;
  if (engine::entriesFromBudget(1000, 0) != 0) {
    recordFailure("entries zero cost", "zero per-entry cost should yield 0");
  }
  ++checks;
  if (engine::entriesFromBudget(5, 50) != 0) {
    recordFailure("entries sub-one", "budget below one entry should yield 0");
  }
}

// Fixed-width part-② observation upper bound: only schema-derived slots are
// counted; map nodes, strings, ORT scratch and JS marshaling stay excluded.
static void fixedEstimateChecks() {
  const std::size_t n = 1000;

  // Single-row raw features only: no batch-level aux slots, no window samples.
  {
    schema::TabularSchema schema;
    schema::ContinuousFeature a; a.name = "a"; a.op = "raw"; a.source = {"a"};
    schema::ContinuousFeature b; b.name = "b"; b.op = "raw"; b.source = {"b"};
    schema.continuous.push_back(a);
    schema.continuous.push_back(b);

    const auto est = engine::estimateFixedFeatureBytes(n, schema);
    ++checks;
    if (est.matrixBytes != n * 2 * sizeof(double) || est.auxBytes != 0 ||
        est.windowBytes != 0 || est.groupKeyBytes != 0 ||
        est.groupIndexBytes != 0 || est.denomBytes != 0 ||
        est.copyBytes != n * 2 * sizeof(double) ||
        est.totalBytes != est.matrixBytes + est.copyBytes) {
      recordFailure("fixed estimate raw", "fixed-width bytes mismatch");
    }
  }

  // One rolling window (size 3) + one categorical: F=2, W=1, 3 window samples.
  {
    schema::TabularSchema schema;
    schema::ContinuousFeature rm;
    rm.name = "rm";
    rm.op = "rolling_mean";
    rm.source = {"x"};
    schema::WindowSpec win;
    win.size = 3;
    rm.window = win;
    schema.continuous.push_back(rm);
    schema::CategoricalFeature cat;
    cat.name = "cat";
    cat.source = "c";
    schema.categorical.push_back(cat);

    const auto est = engine::estimateFixedFeatureBytes(n, schema);
    const std::size_t auxPerRow = sizeof(std::size_t) + sizeof(double) + sizeof(bool) +
                                  sizeof(engine::CalendarDate);
    ++checks;
    if (est.matrixBytes != n * 2 * sizeof(double)) {
      recordFailure("fixed estimate matrix", "feature matrix bytes mismatch");
    }
    ++checks;
    if (est.auxBytes != n * 1 * auxPerRow) {
      recordFailure("fixed estimate aux", "aux slot bytes mismatch");
    }
    ++checks;
    if (est.windowBytes != 3 * (sizeof(std::size_t) + sizeof(double))) {
      recordFailure("fixed estimate window", "window sample bytes mismatch");
    }
    ++checks;
    if (est.copyBytes != n * 2 * sizeof(double) || est.groupIndexBytes != 0 ||
        est.denomBytes != 0) {
      recordFailure("fixed estimate copy", "output copy / index / denom bytes mismatch");
    }
  }

  // A duration-kind window's candidate count is decided at runtime by the date
  // range, so its sample buffer stays excluded from the static estimate: no
  // window samples, but the batch-level aux slot is still counted.
  {
    schema::TabularSchema schema;
    schema::ContinuousFeature rm;
    rm.name = "rm";
    rm.op = "rolling_mean";
    rm.source = {"x"};
    schema::WindowSpec win;
    win.kind = schema::WindowKind::Duration;
    win.size = 3;  // ignored by the static estimate for a duration window
    rm.window = win;
    schema.continuous.push_back(rm);

    const auto est = engine::estimateFixedFeatureBytes(n, schema);
    const std::size_t auxPerRow = sizeof(std::size_t) + sizeof(double) + sizeof(bool) +
                                  sizeof(engine::CalendarDate);
    ++checks;
    if (est.matrixBytes != n * 1 * sizeof(double)) {
      recordFailure("fixed estimate duration matrix", "feature matrix bytes mismatch");
    }
    ++checks;
    if (est.auxBytes != n * 1 * auxPerRow) {
      recordFailure("fixed estimate duration aux", "aux slot bytes mismatch");
    }
    ++checks;
    if (est.windowBytes != 0) {
      recordFailure("fixed estimate duration window", "duration window samples should be excluded");
    }
    ++checks;
    if (est.copyBytes != n * 1 * sizeof(double) || est.groupIndexBytes != 0 ||
        est.denomBytes != 0) {
      recordFailure("fixed estimate duration copy", "output copy bytes mismatch");
    }
  }

  // One grouped share feature (two groupBy columns) plus a rowKey: fixed-coefficient
  // grouping/key strings and hash slots are charged per row.
  {
    schema::TabularSchema schema;
    schema.rowKey = "id";
    schema::ContinuousFeature sh;
    sh.name = "share";
    sh.op = "share";
    sh.source = {"v"};
    schema::GroupingSpec g;
    g.groupBy = std::vector<std::string>{"c1", "c2"};
    g.missingGroupPolicy = "missing";
    sh.grouping = g;
    schema.continuous.push_back(sh);

    const auto est = engine::estimateFixedFeatureBytes(n, schema);
    const std::size_t slots = 2;   // 1 grouping feature + 1 rowKey key
    const std::size_t parts = 3;   // 2 groupBy columns + 1 rowKey part
    const std::size_t expectedKeys =
        n * slots * engine::kKeySlotOverhead + n * parts * engine::kKeyPartChars;
    ++checks;
    if (est.groupKeyBytes != expectedKeys) {
      recordFailure("fixed estimate group keys", "grouping/row-key bytes mismatch");
    }
    ++checks;
    if (est.copyBytes != n * 1 * sizeof(double) ||
        est.groupIndexBytes != n * sizeof(std::size_t) ||
        est.denomBytes != n * sizeof(double)) {
      recordFailure("fixed estimate group index/denom", "index/denom bytes mismatch");
    }
    ++checks;
    if (est.totalBytes !=
        est.matrixBytes + est.auxBytes + est.windowBytes + est.groupKeyBytes +
            est.copyBytes + est.groupIndexBytes + est.denomBytes) {
      recordFailure("fixed estimate group keys total", "total should include all fixed slots");
    }
  }

  // Overflowing fixed estimate: the second-stage product (elements×sizeof) must
  // be detected and fall back to sentinel max on every field, not a wrapped
  // small value.
  {
    schema::TabularSchema schema;
    schema::ContinuousFeature a;
    a.name = "a";
    a.op = "raw";
    a.source = {"a"};
    schema.continuous.push_back(a);

    const std::size_t max = std::numeric_limits<std::size_t>::max();
    const std::size_t huge = max / sizeof(double) + 1;
    const auto est = engine::estimateFixedFeatureBytes(huge, schema);
    ++checks;
    if (est.matrixBytes != max || est.auxBytes != max || est.windowBytes != max ||
        est.groupKeyBytes != max || est.copyBytes != max || est.groupIndexBytes != max ||
        est.denomBytes != max || est.totalBytes != max) {
      recordFailure("fixed estimate overflow", "overflow did not fall back to sentinel max");
    }
  }

  // Grouped schema at the same huge row count: grouping second-stage products and
  // their checked add must also land on the sentinel instead of wrapping.
  {
    schema::TabularSchema schema;
    schema.rowKey = "id";
    schema::ContinuousFeature sh;
    sh.name = "share";
    sh.op = "share";
    sh.source = {"v"};
    schema::GroupingSpec g;
    g.groupBy = std::vector<std::string>{"c1", "c2"};
    g.missingGroupPolicy = "missing";
    sh.grouping = g;
    schema.continuous.push_back(sh);

    const std::size_t max = std::numeric_limits<std::size_t>::max();
    const std::size_t huge = max / sizeof(double) + 1;
    const auto est = engine::estimateFixedFeatureBytes(huge, schema);
    ++checks;
    if (est.matrixBytes != max || est.auxBytes != max || est.windowBytes != max ||
        est.groupKeyBytes != max || est.copyBytes != max || est.groupIndexBytes != max ||
        est.denomBytes != max || est.totalBytes != max) {
      recordFailure("fixed estimate grouping overflow",
                    "grouping overflow did not fall back to sentinel max");
    }
  }
}

// Session-resident observation estimates: streaming cross-chunk group state and
// the loaded vocab map. Observation-only pure functions; no admission gating.
static void residentEstimateChecks() {
  // Zero cardinality: every resident term is zero; measured facts are zero too.
  {
    const auto est = engine::estimateStreamResidentBytes(0, 0, 0, 0, 0, 0, 0, 0, 0);
    ++checks;
    if (est.featureMapBytes != 0 || est.cumsumBytes != 0 || est.rollingBytes != 0 ||
        est.prefixBytes != 0 || est.totalBytes != 0 || est.keyBytesActual != 0 ||
        est.rollingSamples != 0) {
      recordFailure("resident stream empty", "zero-cardinality resident bytes must be 0");
    }
  }

  // Structural estimate: two stream features, cumsum/rolling/prefix groups and a
  // retained rolling sample total. Each entry charges node overhead + key chars +
  // state value; rolling adds the per-sample payload on top of the RollingState.
  // The measured counts/key bytes are echoed back unchanged.
  {
    const std::size_t features = 2;
    const std::size_t cumsum = 10;
    const std::size_t cumsumBuckets = 13;
    const std::size_t rolling = 8;
    const std::size_t rollingBuckets = 11;
    const std::size_t prefix = 5;
    const std::size_t prefixBuckets = 7;
    const std::size_t samples = 24;
    const std::size_t keyBytesActual = 137;
    const auto est = engine::estimateStreamResidentBytes(
        features, cumsum, cumsumBuckets, rolling, rollingBuckets, prefix,
        prefixBuckets, samples, keyBytesActual);

    const auto block = [&](std::size_t entries, std::size_t valueBytes) {
      return entries * (engine::kKeySlotOverhead + engine::kKeyPartChars +
                        engine::kResidentAllocBytes + engine::kResidentBucketBytes +
                        valueBytes);
    };
    const std::size_t featureMap =
        features * (engine::kKeySlotOverhead + engine::kKeyPartChars +
                    sizeof(engine::FeatureStreamState));
    const std::size_t cumsumBytes = block(cumsum, sizeof(engine::CumSumState));
    const std::size_t rollingBytes =
        block(rolling, sizeof(engine::RollingState)) + samples * sizeof(engine::RollingSample);
    const std::size_t prefixBytes = block(prefix, sizeof(engine::PrefixShareState));

    ++checks;
    if (est.featureMapBytes != featureMap || est.cumsumBytes != cumsumBytes ||
        est.rollingBytes != rollingBytes || est.prefixBytes != prefixBytes) {
      recordFailure("resident stream blocks", "stream resident per-map bytes mismatch");
    }
    ++checks;
    if (est.totalBytes != featureMap + cumsumBytes + rollingBytes + prefixBytes) {
      recordFailure("resident stream total", "stream total must sum all resident maps");
    }
    ++checks;
    if (est.featureCount != features || est.cumsumEntries != cumsum ||
        est.cumsumBuckets != cumsumBuckets || est.rollingEntries != rolling ||
        est.rollingBuckets != rollingBuckets || est.prefixEntries != prefix ||
        est.prefixBuckets != prefixBuckets || est.rollingSamples != samples ||
        est.keyBytesActual != keyBytesActual) {
      recordFailure("resident stream facts", "measured facts must echo back unchanged");
    }
  }

  // §16.4.11 forecasting pool: the live stream count and the carried feature-row
  // payload are measured facts; the payload is added to the total as-is so a
  // carried row buffer shows up even when no group state exists at all.
  {
    const std::size_t sequenceStreams = 3;
    const std::size_t featureRowBytes = 4096;
    const auto explored = engine::estimateStreamResidentBytes(0, 0, 0, 0, 0, 0, 0, 0, 0,
                                                              engine::kKeyPartChars,
                                                              sequenceStreams,
                                                              featureRowBytes);
    ++checks;
    if (explored.sequenceStreams != sequenceStreams ||
        explored.featureRowBytes != featureRowBytes) {
      recordFailure("resident forecast pool facts", "pool facts must echo back unchanged");
    }
    ++checks;
    if (explored.totalBytes != featureRowBytes) {
      recordFailure("resident forecast pool total",
                    "row payload must be the whole total when no group state exists");
    }
    const auto both = engine::estimateStreamResidentBytes(1, 0, 0, 0, 0, 0, 0, 0, 0,
                                                          engine::kKeyPartChars, 1,
                                                          featureRowBytes);
    const std::size_t featureMap =
        1 * (engine::kKeySlotOverhead + engine::kKeyPartChars +
             sizeof(engine::FeatureStreamState));
    ++checks;
    if (both.totalBytes != featureMap + featureRowBytes) {
      recordFailure("resident forecast pool sum",
                    "row payload must add to the structural estimate");
    }
  }

  // Vocab map: entries × (node overhead + int value) plus fixed character ceiling.
  // Measured entry/bucket/key-byte facts are echoed back unchanged.
  {
    const std::size_t entries = 100;
    const std::size_t buckets = 127;
    const std::size_t keyBytesActual = 640;
    const auto est = engine::estimateVocabResidentBytes(entries, buckets, keyBytesActual);
    const std::size_t entryBytes =
        entries * (engine::kKeySlotOverhead + engine::kResidentAllocBytes +
                   engine::kResidentBucketBytes + sizeof(std::string) + sizeof(int));
    const std::size_t keyBytesEstimated = entries * engine::kKeyPartChars;
    ++checks;
    if (est.entryBytes != entryBytes || est.keyBytesEstimated != keyBytesEstimated ||
        est.totalBytes != entryBytes + keyBytesEstimated) {
      recordFailure("resident vocab", "vocab resident bytes mismatch");
    }
    ++checks;
    if (est.entryCount != entries || est.bucketCount != buckets ||
        est.keyBytesActual != keyBytesActual) {
      recordFailure("resident vocab facts", "measured facts must echo back unchanged");
    }
  }

  // Overflow falls back to sentinel max on every estimate field instead of
  // wrapping; measured facts are retained as the input.
  {
    const std::size_t max = std::numeric_limits<std::size_t>::max();
    const std::size_t huge = max / engine::kKeySlotOverhead + 1;
    const auto stream = engine::estimateStreamResidentBytes(
        huge, huge, huge, huge, huge, huge, huge, huge, huge);
    ++checks;
    if (stream.featureMapBytes != max || stream.cumsumBytes != max ||
        stream.rollingBytes != max || stream.prefixBytes != max || stream.totalBytes != max) {
      recordFailure("resident stream overflow", "stream overflow did not fall back to sentinel");
    }
    const auto vocab = engine::estimateVocabResidentBytes(huge, huge, huge);
    ++checks;
    if (vocab.entryBytes != max || vocab.keyBytesEstimated != max || vocab.totalBytes != max) {
      recordFailure("resident vocab overflow", "vocab overflow did not fall back to sentinel");
    }
  }
}

// Forecasting (§16.4): sliding-window schema parsing, three-dimensional contract
// alignment and the direct multi-step [N, H] output reader. Pure host TU, no ORT.
static void forecastingChecks() {
  const char* kForecastingSchema =
      R"({"task":"forecasting","timeColumn":"t","windowLength":3,"horizon":2,"stride":2,"target":"y",
"features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]},{"name":"f1","op":"raw","source":["f1"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",3,2],"columns":["f0","f1"]}],
"output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})";

  // Valid schema: window length L, horizon H, stride and target parse through.
  {
    ++checks;
    try {
      auto schema = schema::parseSchema(kForecastingSchema, "schema.json");
      ++checks;
      if (schema.task != schema::Task::Forecasting || schema.windowLength != 3 ||
          schema.stride != 2 || !schema.target.has_value() || *schema.target != "y" ||
          schema.output.horizon != 2) {
        recordFailure("forecasting schema fields", "windowLength/horizon/stride/target mismatch");
      }
      ++checks;
      if (schema.inputs[0].shape.size() != 3 || schema.inputs[0].shape[1] != "3" ||
          schema.inputs[0].shape[2] != "2") {
        recordFailure("forecasting input rank", "input must be [N, L, F]");
      }
    } catch (const TabularException& e) {
      recordFailure("forecasting valid schema", e.what());
    }
  }

  // Slice length / horizon / stride must be positive integers.
  expectSchemaCode(
      R"({"task":"forecasting","windowLength":0,"horizon":2,"features":{"continuous":[]},"inputs":[],"output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "forecasting windowLength zero");
  expectSchemaCode(
      R"({"task":"forecasting","windowLength":3,"horizon":0,"features":{"continuous":[]},"inputs":[],"output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "forecasting horizon zero");
  expectSchemaCode(
      R"({"task":"forecasting","windowLength":3,"horizon":2,"stride":0,"features":{"continuous":[]},"inputs":[],"output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "forecasting stride zero");

  // Required slice parameters are missing on the forecasting task.
  expectSchemaCode(
      R"({"task":"forecasting","horizon":2,"features":{"continuous":[]},"inputs":[],"output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "forecasting missing windowLength");
  expectSchemaCode(
      R"({"task":"forecasting","windowLength":3,"features":{"continuous":[]},"inputs":[],"output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "forecasting missing horizon");

  // Time-series parameters are rejected on every non-forecasting task.
  expectSchemaCode(
      R"({"task":"regression","windowLength":3,"horizon":2,"features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],"output":{"task":"regression","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "regression carries forecasting fields");

  // Forecasting output must be identity regression; labels / non-regression kind
  // are rejected at load.
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":3,"horizon":2,"features":{"continuous":[]},"inputs":[],"output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression","activation":"identity","labels":["a"]}})",
      TabularErrorCode::ConfigInvalid, "forecasting labels");
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":3,"horizon":2,"features":{"continuous":[]},"inputs":[],"output":{"task":"forecasting","name":"y","dtype":"float32","kind":"logits","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "forecasting logits kind");

  // Forecasting requires a timeColumn: window order follows the declared time.
  expectSchemaCode(
      R"({"task":"forecasting","windowLength":3,"horizon":2,"features":{"continuous":[]},"inputs":[],"output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::MissingTimeColumn, "forecasting missing timeColumn");

  // Contract: a rank-3 [N, L, F] metadata input matching L and F resolves.
  {
    auto schema = schema::parseSchema(kForecastingSchema, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, 3, 2}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 2}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
    } catch (const TabularException& e) {
      recordFailure("forecasting contract match", e.what());
    }
  }

  // Contract: a rank-2 metadata input for a forecasting schema is a mismatch.
  {
    auto schema = schema::parseSchema(kForecastingSchema, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, 2}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 2}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("forecasting rank-2 input", "did not reject rank-2 metadata input");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "forecasting rank-2 input");
    }
  }

  // Contract: the output width must match the declared horizon H.
  {
    auto schema = schema::parseSchema(kForecastingSchema, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {-1, 3, 2}));
    metadata.outputs.push_back(tensorInfo("y", core::DType::Float32, {-1, 3}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("forecasting horizon mismatch", "did not reject output width != H");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "forecasting horizon mismatch");
    }
  }

  // Reader: a finite [N, H] vector fills one multi-step vector per window.
  {
    auto out = makeOutput(schema::Task::Forecasting, schema::OutputKind::Regression,
                          schema::Activation::Identity, std::nullopt, {});
    out.horizon = 2;
    const auto preds = engine::readOutputsBinding(
        out, std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}.data(), {2, 2}, 2);
    ++checks;
    if (preds.size() != 2 || preds[0].classification || preds[1].classification ||
        preds[0].forecastValues.size() != 2 || preds[1].forecastValues.size() != 2 ||
        preds[0].forecastValues[0] != 1.0 || preds[0].forecastValues[1] != 2.0 ||
        preds[1].forecastValues[0] != 3.0 || preds[1].forecastValues[1] != 4.0) {
      recordFailure("forecasting finite vector", "forecast value mismatch");
    }
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    expectReaderCode(out, {nan, 2.0f}, {1, 2}, 1, TabularErrorCode::OutOfRangeOutput,
                     "forecasting NaN step");
    expectReaderCode(out, {1.0f, 2.0f, 3.0f}, {1, 3}, 1,
                     TabularErrorCode::ModelContractMismatch, "forecasting width mismatch");
  }

  // Sliding-window slicing (inference-only): starts are every L-length
  // window that fits in the ordered sequence; stride slides the start.
  {
    const auto one = engine::forecastingWindowStarts(5, 3, 1);
    ++checks;
    if (one.size() != 3 || one[0] != 0 || one[1] != 1 || one[2] != 2) {
      recordFailure("forecasting windows stride 1", "window starts mismatch");
    }
    const auto two = engine::forecastingWindowStarts(5, 3, 2);
    ++checks;
    if (two.size() != 2 || two[0] != 0 || two[1] != 2) {
      recordFailure("forecasting windows stride 2", "window starts mismatch");
    }
    ++checks;
    if (engine::forecastingWindowCount(5, 3, 2) != 2) {
      recordFailure("forecasting window count", "expected two windows");
    }
    ++checks;
    if (engine::forecastingWindowCount(2, 3, 1) != 0) {
      recordFailure("forecasting short sequence count", "no window below L");
    }
    ++checks;
    try {
      engine::forecastingWindowStarts(5, 3, 0);
      recordFailure("forecasting zero stride", "did not throw CONFIG_INVALID");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ConfigInvalid, "forecasting zero stride");
    }
  }

  // A sequence shorter than L cannot form one window: SERIES_TOO_SHORT at slicing.
  {
    ++checks;
    try {
      engine::forecastingWindowStarts(2, 3, 1);
      recordFailure("forecasting short sequence", "did not throw SERIES_TOO_SHORT");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::SeriesTooShort, "forecasting short sequence");
    }
  }

  // checkedMul: ordinary product, zero factors and overflow all stay arithmetic-safe.
  {
    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    std::size_t out = 0;
    ++checks;
    if (!engine::checkedMul(3, 4, out) || out != 12) {
      recordFailure("checkedMul", "ordinary product mismatch");
    }
    ++checks;
    if (!engine::checkedMul(0, max, out) || out != 0) {
      recordFailure("checkedMul", "zero left factor not zero");
    }
    ++checks;
    if (!engine::checkedMul(max, 0, out) || out != 0) {
      recordFailure("checkedMul", "zero right factor not zero");
    }
    ++checks;
    if (!engine::checkedMul(max, 1, out) || out != max) {
      recordFailure("checkedMul", "multiply by one boundary mismatch");
    }
    ++checks;
    if (engine::checkedMul(max, 2, out)) {
      recordFailure("checkedMul", "overflow not reported");
    }
  }

  // checkedAdd: ordinary sum, identity and overflow stay arithmetic-safe.
  {
    constexpr std::size_t max = std::numeric_limits<std::size_t>::max();
    std::size_t out = 0;
    ++checks;
    if (!engine::checkedAdd(3, 4, out) || out != 7) {
      recordFailure("checkedAdd", "ordinary sum mismatch");
    }
    ++checks;
    if (!engine::checkedAdd(max, 0, out) || out != max) {
      recordFailure("checkedAdd", "add zero boundary mismatch");
    }
    ++checks;
    if (engine::checkedAdd(max, 1, out)) {
      recordFailure("checkedAdd", "overflow not reported");
    }
  }

  // Time ordinals must be non-decreasing before windowing; equal stamps allowed.
  {
    const long long asc[] = {1, 2, 2, 3};
    const long long desc[] = {1, 3, 2};
    ++checks;
    if (!engine::isNonDecreasingTime(4, asc)) {
      recordFailure("forecasting time order", "non-decreasing sequence rejected");
    }
    ++checks;
    if (engine::isNonDecreasingTime(3, desc)) {
      recordFailure("forecasting time order", "descending sequence accepted");
    }
    ++checks;
    if (!engine::isNonDecreasingTime(1, desc)) {
      recordFailure("forecasting time order", "single row rejected");
    }
  }

  // Part ① input estimate for forecasting charges N·L·F, not T·F.
  {
    schema::TabularSchema fcSchema;
    fcSchema.task = schema::Task::Forecasting;
    fcSchema.windowLength = 3;
    fcSchema.stride = 2;
    fcSchema.inputs.push_back(makeTestBinding({"f0", "f1"}));
    std::size_t bytes = 0;
    // T=5, L=3, stride=2 -> N=2 windows; elements = 2 · 3 · 2 = 12.
    ++checks;
    if (!engine::inputWithinLimit(5, fcSchema, &bytes) ||
        bytes != 2 * 3 * 2 * sizeof(float)) {
      recordFailure("forecasting input budget", "expected N·L·F input bytes");
    }
  }

  // Part ④ result estimate for forecasting charges N·H, not T·H: the budget
  // separates the T-length input sequence from the N derived result windows.
  {
    schema::TabularSchema fcSchema;
    fcSchema.task = schema::Task::Forecasting;
    fcSchema.windowLength = 3;
    fcSchema.stride = 2;
    fcSchema.inputs.push_back(makeTestBinding({"f0", "f1"}));
    fcSchema.output = makeOutput(schema::Task::Forecasting, schema::OutputKind::Regression,
                                 schema::Activation::Identity, std::nullopt, {});
    fcSchema.output.horizon = 2;
    std::size_t bytes = 0;
    // T=5 -> N=2 windows; result bytes = N·H·sizeof(double) = 2·2·8 = 32.
    ++checks;
    if (!engine::batchWithinBudget(5, 2, fcSchema, &bytes) ||
        bytes != 2 * 3 * 2 * sizeof(float) + 2 * 2 * sizeof(double)) {
      recordFailure("forecasting result budget", "expected N·H result bytes, not T·H");
    }
  }
}

// Pure-logic output binding reader (no ORT): shape/batch alignment, activation
// dispatch, finite / [0,1] / probability-sum checks and label mapping.
static void outputReaderChecks() {
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  const auto inf = std::numeric_limits<float>::infinity();

  // Regression: a finite scalar passes; non-finite and a multi-column output
  // are rejected.
  {
    const auto out = makeOutput(schema::Task::Regression, schema::OutputKind::Regression,
                                schema::Activation::Identity, std::nullopt, {});
    const auto preds = engine::readOutputsBinding(out, std::vector<float>{3.25f}.data(),
                                                  {1, 1}, 1);
    ++checks;
    if (preds.size() != 1 || preds[0].classification || preds[0].value != 3.25) {
      recordFailure("regression finite value", "prediction mismatch");
    }
    expectReaderCode(out, {nan}, {1, 1}, 1, TabularErrorCode::OutOfRangeOutput, "regression NaN");
    expectReaderCode(out, {inf}, {1, 1}, 1, TabularErrorCode::OutOfRangeOutput, "regression Inf");
    expectReaderCode(out, {1.0f, 2.0f}, {1, 2}, 1, TabularErrorCode::ModelContractMismatch,
                     "regression multi-column");
  }

  // Single-column binary, sigmoid over logits. logit 0 -> p 0.5 on both sides.
  {
    const auto out = makeOutput(schema::Task::Classification, schema::OutputKind::Logits,
                                schema::Activation::Sigmoid, 1, {"否", "是"});
    const auto preds = engine::readOutputsBinding(out, std::vector<float>{0.0f}.data(), {1, 1}, 1);
    ++checks;
    if (preds.size() != 1 || preds[0].probabilities.size() != 2 ||
        std::abs(preds[0].probabilities[0] - 0.5) > 1e-6 ||
        std::abs(preds[0].probabilities[1] - 0.5) > 1e-6) {
      recordFailure("binary sigmoid logit 0", "probability mismatch");
    }
    expectReaderCode(out, {nan}, {1, 1}, 1, TabularErrorCode::OutOfRangeOutput,
                    "binary sigmoid NaN logit");
  }

  // Single-column binary, already probabilities (identity). 0.8 on the positive
  // class fills the complement on the other class.
  {
    const auto out = makeOutput(schema::Task::Classification, schema::OutputKind::Probabilities,
                                schema::Activation::Identity, 1, {"否", "是"});
    const auto preds = engine::readOutputsBinding(out, std::vector<float>{0.8f}.data(), {1, 1}, 1);
    ++checks;
    if (preds[0].classIndex != 1 || preds[0].label != "是" ||
        std::abs(preds[0].probabilities[1] - 0.8) > 1e-6 ||
        std::abs(preds[0].probabilities[0] - 0.2) > 1e-6) {
      recordFailure("binary identity 0.8", "label/probability mismatch");
    }
    expectReaderCode(out, {1.2f}, {1, 1}, 1, TabularErrorCode::OutOfRangeOutput,
                     "binary probability > 1");
    expectReaderCode(out, {-0.1f}, {1, 1}, 1, TabularErrorCode::OutOfRangeOutput,
                     "binary probability < 0");
  }

  // Multi-class softmax over logits: equal logits give a uniform vector, argmax
  // ties break to the first index.
  {
    const auto out = makeOutput(schema::Task::Classification, schema::OutputKind::Logits,
                                schema::Activation::Softmax, std::nullopt, {"a", "b", "c"});
    const auto preds = engine::readOutputsBinding(
        out, std::vector<float>{1.0f, 1.0f, 1.0f}.data(), {1, 3}, 1);
    ++checks;
    double sum = 0.0;
    for (const double p : preds[0].probabilities) sum += p;
    if (preds[0].classIndex != 0 || preds[0].label != "a" || std::abs(sum - 1.0) > 1e-9) {
      recordFailure("multiclass softmax uniform", "prediction mismatch");
    }
    expectReaderCode(out, {nan, 1.0f, 1.0f}, {1, 3}, 1, TabularErrorCode::OutOfRangeOutput,
                     "multiclass softmax NaN logit");
  }

  // Multi-class identity probabilities: argmax picks the largest declared
  // column and maps it through the labels table.
  {
    const auto out = makeOutput(schema::Task::Classification, schema::OutputKind::Probabilities,
                                schema::Activation::Identity, std::nullopt, {"a", "b", "c"});
    const auto preds = engine::readOutputsBinding(
        out, std::vector<float>{0.2f, 0.3f, 0.5f}.data(), {1, 3}, 1);
    ++checks;
    if (preds[0].classIndex != 2 || preds[0].label != "c") {
      recordFailure("multiclass identity argmax", "label mismatch");
    }
    expectReaderCode(out, {0.2f, 0.9f, -0.1f}, {1, 3}, 1, TabularErrorCode::OutOfRangeOutput,
                     "multiclass probability < 0");
    expectReaderCode(out, {0.2f, 0.2f, 0.2f}, {1, 3}, 1, TabularErrorCode::OutOfRangeOutput,
                     "multiclass probability sum off");
    expectReaderCode(out, {0.2f, nan, 0.8f}, {1, 3}, 1, TabularErrorCode::OutOfRangeOutput,
                     "multiclass probability NaN");
  }

  // Shape / batch alignment violations are contract mismatches, not range errors.
  {
    const auto out = makeOutput(schema::Task::Regression, schema::OutputKind::Regression,
                                schema::Activation::Identity, std::nullopt, {});
    expectReaderCode(out, {1.0f}, {1}, 1, TabularErrorCode::ModelContractMismatch, "output rank 1");
    expectReaderCode(out, {1.0f, 2.0f}, {2, 1}, 1, TabularErrorCode::ModelContractMismatch,
                     "output batch mismatch");
    expectReaderCode(out, {1.0f}, {-1, 1}, 1, TabularErrorCode::ModelContractMismatch,
                     "negative row dimension");
    expectReaderCode(out, {1.0f}, {1, -1}, 1, TabularErrorCode::ModelContractMismatch,
                     "negative class dimension");
    expectReaderCode(out, {1.0f}, {0, 1}, 1, TabularErrorCode::ModelContractMismatch,
                     "zero row dimension");

    const auto bin = makeOutput(schema::Task::Classification, schema::OutputKind::Logits,
                                schema::Activation::Sigmoid, 1, {"否", "是"});
    expectReaderCode(bin, {0.1f, 0.2f, 0.3f}, {1, 3}, 1, TabularErrorCode::ModelContractMismatch,
                     "binary output must be single column");

    const auto mc = makeOutput(schema::Task::Classification, schema::OutputKind::Logits,
                               schema::Activation::Softmax, std::nullopt, {"a", "b", "c"});
    expectReaderCode(mc, {}, {1, 0}, 1, TabularErrorCode::ModelContractMismatch,
                     "multiclass zero columns");
    expectReaderCode(mc, {0.5f}, {1, 1}, 1, TabularErrorCode::ModelContractMismatch,
                     "multiclass single column");

    // Overflow: 2^62 rows x 4 classes wraps size_t; rejected before any data access.
    const int64_t big = static_cast<int64_t>(1) << 62;
    expectReaderCode(mc, {}, {big, 4}, static_cast<std::size_t>(big),
                     TabularErrorCode::ModelContractMismatch, "element count overflow");
  }
}

static void providerConsistencyChecks() {
  // Unique reported without a candidate: reject instead of reading slot 0.
  {
    FakeResolutionProvider fake;
    fake.resolution = engine::LocalTimeResolution::Unique;
    fake.count = 0;
    engine::CalendarDate date;
    ++checks;
    try {
      engine::parseCalendarCell(engine::CellValue(std::string("1970-01-01T00:00:00")), nullptr, fake,
                                date);
      recordFailure("unique without candidate", "did not reject");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::InvalidTime, "unique without candidate");
    }
  }
  // Ambiguous reported with a single candidate: rejected on the consistency check.
  {
    FakeResolutionProvider fake;
    fake.resolution = engine::LocalTimeResolution::Ambiguous;
    fake.count = 1;
    engine::CalendarDate date;
    ++checks;
    try {
      engine::parseCalendarCell(engine::CellValue(std::string("1970-01-01T00:00:00")), nullptr, fake,
                                date);
      recordFailure("ambiguous with one candidate", "did not reject");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::InvalidTime, "ambiguous with one candidate");
    }
  }
}

static void expectResolution(const engine::ITimezoneProvider& tz, int y, int mo, int d,
                             int h, int mi, int s, engine::LocalTimeResolution res,
                             int count, int64_t c0, int64_t c1, const std::string& label) {
  engine::CivilDateTime local{y, mo, d, h, mi, s};
  const auto cand = tz.resolveLocalTime(local);
  ++checks;
  if (cand.resolution != res || cand.count != static_cast<uint8_t>(count)) {
    recordFailure(label, "resolution/count mismatch");
    return;
  }
  if (count >= 1 && cand.epochSeconds[0] != c0) recordFailure(label, "first candidate mismatch");
  if (count >= 2 && cand.epochSeconds[1] != c1) recordFailure(label, "second candidate mismatch");
}

static void expectLocalCivil(const engine::ITimezoneProvider& tz, long long epoch, int y, int mo,
                             int d, const std::string& label) {
  const auto civil = tz.toLocalCivil(epoch);
  ++checks;
  if (civil.year != y || civil.month != mo || civil.day != d) {
    recordFailure(label, "civil date mismatch");
  }
}

static void tzdbRealRuleChecks() {
  auto ny = engine::makeTzdbProvider("America/New_York");
  auto london = engine::makeTzdbProvider("Europe/London");
  ++checks;
  if (!ny || !london) recordFailure("embedded tzdb lookup", "missing a bundled zone");
  if (!ny || !london) return;

  // New York 2024 DST transitions (fixed 2026f snapshot).
  // Spring forward 2024-03-10 02:00 -> 03:00: 02:30 does not exist.
  expectResolution(*ny, 2024, 3, 10, 2, 30, 0, engine::LocalTimeResolution::Nonexistent, 0,
                   0, 0, "NY spring 02:30 nonexistent");
  expectResolution(*ny, 2024, 3, 10, 1, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   1710052200, 0, "NY spring 01:30 unique before jump");
  expectResolution(*ny, 2024, 3, 10, 3, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   1710055800, 0, "NY spring 03:30 unique after jump");
  // Fall back 2024-11-03 02:00 -> 01:00: 01:30 repeats across two offsets.
  expectResolution(*ny, 2024, 11, 3, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2,
                   1730611800, 1730615400, "NY fall 01:30 ambiguous");
  expectResolution(*ny, 2024, 11, 3, 0, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   1730608200, 0, "NY fall 00:30 unique");
  expectResolution(*ny, 2024, 11, 3, 2, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   1730619000, 0, "NY fall 02:30 unique");

  // epoch -> local civil date.
  expectLocalCivil(*ny, 1710000000, 2024, 3, 9, "NY epoch 1710000000 local date");
  expectLocalCivil(*ny, 1730000000, 2024, 10, 26, "NY epoch 1730000000 local date");

  // London 2024: spring 2024-03-31 01:00 -> 02:00; fall 2024-10-27 02:00 -> 01:00.
  expectResolution(*london, 2024, 3, 31, 1, 30, 0, engine::LocalTimeResolution::Nonexistent, 0,
                   0, 0, "London spring 01:30 nonexistent");
  expectResolution(*london, 2024, 3, 31, 0, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   1711845000, 0, "London spring 00:30 unique");
  expectResolution(*london, 2024, 3, 31, 2, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   1711848600, 0, "London spring 02:30 unique");
  expectResolution(*london, 2024, 10, 27, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2,
                   1729989000, 1729992600, "London fall 01:30 ambiguous");
  expectResolution(*london, 2024, 10, 27, 0, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   1729985400, 0, "London fall 00:30 unique");
  expectResolution(*london, 2024, 10, 27, 2, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   1729996200, 0, "London fall 02:30 unique");
  expectLocalCivil(*london, 1710000000, 2024, 3, 9, "London epoch 1710000000 local date");
  expectLocalCivil(*london, 1730000000, 2024, 10, 27, "London epoch 1730000000 local date");

  // Future years (2025/2026) follow the POSIX footer's recurring annual rule once
  // past the last explicit transition; values matched against zoneinfo 2026f.
  // New York 2025.
  expectResolution(*ny, 2025, 3, 9, 1, 30, 0, engine::LocalTimeResolution::Unique, 1, 1741501800, 0,
                   "NY 2025 spring 01:30 unique");
  expectResolution(*ny, 2025, 3, 9, 2, 30, 0, engine::LocalTimeResolution::Nonexistent, 0, 0, 0,
                   "NY 2025 spring 02:30 nonexistent");
  expectResolution(*ny, 2025, 3, 9, 3, 30, 0, engine::LocalTimeResolution::Unique, 1, 1741505400, 0,
                   "NY 2025 spring 03:30 unique");
  expectResolution(*ny, 2025, 11, 2, 0, 30, 0, engine::LocalTimeResolution::Unique, 1, 1762057800, 0,
                   "NY 2025 fall 00:30 unique");
  expectResolution(*ny, 2025, 11, 2, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2, 1762061400,
                   1762065000, "NY 2025 fall 01:30 ambiguous");
  expectResolution(*ny, 2025, 11, 2, 2, 30, 0, engine::LocalTimeResolution::Unique, 1, 1762068600, 0,
                   "NY 2025 fall 02:30 unique");
  // New York 2026.
  expectResolution(*ny, 2026, 3, 8, 1, 30, 0, engine::LocalTimeResolution::Unique, 1, 1772951400, 0,
                   "NY 2026 spring 01:30 unique");
  expectResolution(*ny, 2026, 3, 8, 2, 30, 0, engine::LocalTimeResolution::Nonexistent, 0, 0, 0,
                   "NY 2026 spring 02:30 nonexistent");
  expectResolution(*ny, 2026, 3, 8, 3, 30, 0, engine::LocalTimeResolution::Unique, 1, 1772955000, 0,
                   "NY 2026 spring 03:30 unique");
  expectResolution(*ny, 2026, 11, 1, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2, 1793511000,
                   1793514600, "NY 2026 fall 01:30 ambiguous");
  expectResolution(*ny, 2026, 11, 1, 2, 30, 0, engine::LocalTimeResolution::Unique, 1, 1793518200, 0,
                   "NY 2026 fall 02:30 unique");
  // London 2025.
  expectResolution(*london, 2025, 3, 30, 0, 30, 0, engine::LocalTimeResolution::Unique, 1, 1743294600, 0,
                   "London 2025 spring 00:30 unique");
  expectResolution(*london, 2025, 3, 30, 1, 30, 0, engine::LocalTimeResolution::Nonexistent, 0, 0, 0,
                   "London 2025 spring 01:30 nonexistent");
  expectResolution(*london, 2025, 3, 30, 2, 30, 0, engine::LocalTimeResolution::Unique, 1, 1743298200, 0,
                   "London 2025 spring 02:30 unique");
  expectResolution(*london, 2025, 10, 26, 0, 30, 0, engine::LocalTimeResolution::Unique, 1, 1761435000, 0,
                   "London 2025 fall 00:30 unique");
  expectResolution(*london, 2025, 10, 26, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2, 1761438600,
                   1761442200, "London 2025 fall 01:30 ambiguous");
  expectResolution(*london, 2025, 10, 26, 2, 30, 0, engine::LocalTimeResolution::Unique, 1, 1761445800, 0,
                   "London 2025 fall 02:30 unique");
  // London 2026.
  expectResolution(*london, 2026, 3, 29, 0, 30, 0, engine::LocalTimeResolution::Unique, 1, 1774744200, 0,
                   "London 2026 spring 00:30 unique");
  expectResolution(*london, 2026, 3, 29, 1, 30, 0, engine::LocalTimeResolution::Nonexistent, 0, 0, 0,
                   "London 2026 spring 01:30 nonexistent");
  expectResolution(*london, 2026, 3, 29, 2, 30, 0, engine::LocalTimeResolution::Unique, 1, 1774747800, 0,
                   "London 2026 spring 02:30 unique");
  expectResolution(*london, 2026, 10, 25, 0, 30, 0, engine::LocalTimeResolution::Unique, 1, 1792884600, 0,
                   "London 2026 fall 00:30 unique");
  expectResolution(*london, 2026, 10, 25, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2, 1792888200,
                   1792891800, "London 2026 fall 01:30 ambiguous");
  expectResolution(*london, 2026, 10, 25, 2, 30, 0, engine::LocalTimeResolution::Unique, 1, 1792895400, 0,
                   "London 2026 fall 02:30 unique");

  // 2038 (past the last explicit transition): the footer rule is materialized
  // into annual intervals, so spring nonexistent and fall ambiguous must still
  // be detected on the reverse lookup, not reduced to a single guessed offset.
  // Values matched against zoneinfo 2026f.
  expectResolution(*ny, 2038, 1, 1, 12, 0, 0, engine::LocalTimeResolution::Unique, 1,
                   2145978000, 0, "NY 2038-01-01 noon unique (year boundary)");
  expectResolution(*ny, 2038, 3, 14, 1, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   2152161000, 0, "NY 2038 spring 01:30 unique");
  expectResolution(*ny, 2038, 3, 14, 2, 30, 0, engine::LocalTimeResolution::Nonexistent, 0,
                   0, 0, "NY 2038 spring 02:30 nonexistent");
  expectResolution(*ny, 2038, 3, 14, 3, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   2152164600, 0, "NY 2038 spring 03:30 unique");
  expectResolution(*ny, 2038, 11, 7, 0, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   2172717000, 0, "NY 2038 fall 00:30 unique");
  expectResolution(*ny, 2038, 11, 7, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2,
                   2172720600, 2172724200, "NY 2038 fall 01:30 ambiguous");
  expectResolution(*ny, 2038, 11, 7, 2, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   2172727800, 0, "NY 2038 fall 02:30 unique");
  expectResolution(*london, 2038, 3, 28, 0, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   2153349000, 0, "London 2038 spring 00:30 unique");
  expectResolution(*london, 2038, 3, 28, 1, 30, 0, engine::LocalTimeResolution::Nonexistent, 0,
                   0, 0, "London 2038 spring 01:30 nonexistent");
  expectResolution(*london, 2038, 3, 28, 2, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   2153352600, 0, "London 2038 spring 02:30 unique");
  expectResolution(*london, 2038, 10, 31, 0, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   2172094200, 0, "London 2038 fall 00:30 unique");
  expectResolution(*london, 2038, 10, 31, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2,
                   2172097800, 2172101400, "London 2038 fall 01:30 ambiguous");
  expectResolution(*london, 2038, 10, 31, 2, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   2172105000, 0, "London 2038 fall 02:30 unique");

  // 2100 is a Gregorian century year that is NOT a leap year; the footer's
  // last-Sunday (M3.5.0 / M10.5.0) and second-Sunday rules must still land on
  // the zoneinfo-calibrated dates.
  expectResolution(*ny, 2100, 3, 14, 2, 30, 0, engine::LocalTimeResolution::Nonexistent, 0,
                   0, 0, "NY 2100 spring 02:30 nonexistent");
  expectResolution(*ny, 2100, 11, 7, 0, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   4129245000, 0, "NY 2100 fall 00:30 unique");
  expectResolution(*ny, 2100, 11, 7, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2,
                   4129248600, 4129252200, "NY 2100 fall 01:30 ambiguous");
  expectResolution(*london, 2100, 3, 28, 0, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   4109877000, 0, "London 2100 spring 00:30 unique");
  expectResolution(*london, 2100, 3, 28, 1, 30, 0, engine::LocalTimeResolution::Nonexistent, 0,
                   0, 0, "London 2100 spring 01:30 nonexistent");
  expectResolution(*london, 2100, 3, 28, 2, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   4109880600, 0, "London 2100 spring 02:30 unique");
  expectResolution(*london, 2100, 10, 31, 0, 30, 0, engine::LocalTimeResolution::Unique, 1,
                   4128622200, 0, "London 2100 fall 00:30 unique");
  expectResolution(*london, 2100, 10, 31, 1, 30, 0, engine::LocalTimeResolution::Ambiguous, 2,
                   4128625800, 4128629400, "London 2100 fall 01:30 ambiguous");

  // Real reject path: ambiguous / nonexistent offset-less local times are InvalidTime.
  {
    engine::CalendarDate date;
    ++checks;
    try {
      engine::parseCalendarCell(engine::CellValue(std::string("2024-03-10T02:30:00")), nullptr, *ny, date);
      recordFailure("NY nonexistent reject", "did not reject");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::InvalidTime, "NY nonexistent reject");
    }
  }
  {
    engine::CalendarDate date;
    ++checks;
    try {
      engine::parseCalendarCell(engine::CellValue(std::string("2024-11-03T01:30:00")), nullptr, *ny, date);
      recordFailure("NY ambiguous reject", "did not reject");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::InvalidTime, "NY ambiguous reject");
    }
  }
  {
    engine::CalendarDate date;
    ++checks;
    if (!engine::parseCalendarCell(engine::CellValue(std::string("2024-03-10T01:30:00")),
                                  nullptr, *ny, date)) {
      recordFailure("NY unique resolve", "missing");
    } else if (date.year != 2024 || date.month != 3 || date.day != 10) {
      recordFailure("NY unique resolve", "unexpected civil date");
    }
  }

  // A zone absent from the fixed subset resolves to null (unavailable rule set).
  ++checks;
  if (engine::makeTzdbProvider("Asia/Shanghai") != nullptr) {
    recordFailure("unknown tzdb zone", "resolved outside the subset");
  }
}

using nitro::onnx::tabular::isBatchValidationCause;
using nitro::onnx::tabular::batchValidationEnvelope;
using nitro::onnx::tabular::ErrorContext;
using nitro::onnx::tabular::RowSource;

static void envelopeContractChecks() {
  // Codes that ride the BATCH_VALIDATION_FAILED envelope (design §9.4, scheme B).
  const std::vector<TabularErrorCode> causes = {
      TabularErrorCode::FeatureInvalid,
      TabularErrorCode::SchemaTypeMismatch,
      TabularErrorCode::NonFiniteValue,
      TabularErrorCode::MissingTimeColumn,
      TabularErrorCode::InvalidTime,
      TabularErrorCode::DuplicateRowKey,
      TabularErrorCode::MatchMultipleCandidates,
  };
  for (const auto code : causes) {
    ++checks;
    if (!isBatchValidationCause(code)) {
      recordFailure("envelope cause whitelist", tabularErrorCodeName(code));
    }
  }
  // Load-time, run-time and output-validation codes stay outside the envelope.
  const std::vector<TabularErrorCode> nonCauses = {
      TabularErrorCode::ModelRunFailed,
      TabularErrorCode::OutOfRangeOutput,
      TabularErrorCode::ConfigInvalid,
      TabularErrorCode::ModelContractMismatch,
      TabularErrorCode::ModelLoadFailed,
      TabularErrorCode::BatchTooLarge,
      TabularErrorCode::BatchEmpty,
  };
  for (const auto code : nonCauses) {
    ++checks;
    if (isBatchValidationCause(code)) {
      recordFailure("envelope cause whitelist", tabularErrorCodeName(code));
    }
  }

  // The wrapped exception carries the envelope detail under the top-level prefix.
  ++checks;
  const TabularException wrapped(
      TabularErrorCode::BatchValidationFailed,
      batchValidationEnvelope(TabularErrorCode::FeatureInvalid, {}, "feature \"revenue\" row 3"));
  const std::string expected = "BATCH_VALIDATION_FAILED: cause=FEATURE_INVALID; feature \"revenue\" row 3";
  if (wrapped.what() != expected) {
    recordFailure("envelope message form", wrapped.what());
  }
  ++checks;
  if (wrapped.detail() != "cause=FEATURE_INVALID; feature \"revenue\" row 3") {
    recordFailure("envelope detail accessor", wrapped.detail());
  }

  // Structured context packs rowIndex / feature / source ahead of the detail.
  ++checks;
  const ErrorContext sampleCtx{3, "revenue", RowSource::Rows};
  const TabularException ctxWrapped(
      TabularErrorCode::BatchValidationFailed,
      batchValidationEnvelope(TabularErrorCode::FeatureInvalid, sampleCtx,
                              "feature \"revenue\" row 3"),
      sampleCtx);
  const std::string ctxExpected =
      "BATCH_VALIDATION_FAILED: cause=FEATURE_INVALID rowIndex=3 feature=revenue source=rows; feature \"revenue\" row 3";
  if (ctxWrapped.what() != ctxExpected) {
    recordFailure("envelope structured context", ctxWrapped.what());
  }
  ++checks;
  if (ctxWrapped.context().rowIndex != 3 || ctxWrapped.context().feature != "revenue" ||
      ctxWrapped.context().source != RowSource::Rows) {
    recordFailure("envelope context accessor", "structured context did not round-trip");
  }

  // A plain exception keeps its raw detail and empty context.
  ++checks;
  const TabularException plain(TabularErrorCode::FeatureInvalid, "zero divisor");
  if (plain.detail() != "zero divisor") {
    recordFailure("plain detail accessor", plain.detail());
  }
  ++checks;
  if (plain.context().rowIndex.has_value() || !plain.context().feature.empty() ||
      plain.context().source.has_value()) {
    recordFailure("plain context default", "plain exception should carry an empty context");
  }
}

static void invalidTimeContextChecks() {
  engine::UtcTimezoneProvider utc;
  auto expectCtx = [&](const ErrorContext& expected, const std::string& label) {
    engine::CalendarDate date;
    ++checks;
    try {
      engine::parseCalendarCell(engine::CellValue(std::string("not-a-date")), nullptr, utc,
                                date, expected);
      recordFailure(label, "did not reject");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::InvalidTime, label);
      ++checks;
      const auto& ctx = e.context();
      if (ctx.rowIndex != expected.rowIndex || ctx.source != expected.source ||
          ctx.feature != expected.feature) {
        recordFailure(label, "structured context did not round-trip");
      }
    }
  };
  expectCtx(ErrorContext{7, "", RowSource::Rows}, "invalid time rows context");
  expectCtx(ErrorContext{std::nullopt, "", RowSource::History}, "invalid time history context");
}

static void streamingPolicyChecks() {
  auto withOp = [](const std::string& name, const std::string& op) {
    schema::ContinuousFeature f;
    f.name = name;
    f.op = op;
    f.inputs = {{schema::RefKind::Column, "x"}};
    return f;
  };
  auto findEntry = [](const engine::StreamingPolicy& p, const std::string& name)
      -> const engine::StreamingFeature* {
    for (const auto& e : p.features) {
      if (e.name == name) return &e;
    }
    return nullptr;
  };
  auto run = [](const std::vector<schema::ContinuousFeature>& fs) {
    schema::TabularSchema schema;
    schema.continuous = fs;
    return engine::classifyStreaming(schema);
  };

  // Stateless only: raw/arithmetic/time_component and history_and_self share.
  {
    std::vector<schema::ContinuousFeature> fs;
    fs.push_back(withOp("raw", "raw"));
    fs.push_back(withOp("diff", "difference"));
    fs.push_back(withOp("comp", "time_component"));
    auto self = withOp("self", "share");
    self.scope = schema::ShareScope::HistoryAndSelf;
    fs.push_back(self);
    const auto p = run(fs);
    ++checks;
    if (!p.chunkDirectlyRunable || p.hasIncrementalState || p.hasBatchClosure) {
      recordFailure("stateless schema", "expected chunk-directly runnable");
    }
    for (const auto& e : p.features) {
      ++checks;
      if (e.kind != engine::StreamingKind::Stateless) recordFailure(e.name, "expected stateless");
    }
  }

  // Incremental state: rows rolling, cumsum, prefix share, index-axis slope.
  {
    std::vector<schema::ContinuousFeature> fs;
    auto win = withOp("win", "rolling_mean");
    win.window = schema::WindowSpec{};
    win.window->kind = schema::WindowKind::Rows;
    win.window->size = 3;
    fs.push_back(win);
    fs.push_back(withOp("cum", "cumsum"));
    auto pref = withOp("pref", "share");
    pref.scope = schema::ShareScope::Prefix;
    fs.push_back(pref);
    auto idx = withOp("idx", "trend_slope");
    idx.slopeAxis = schema::SlopeAxis::Index;
    fs.push_back(idx);
    const auto p = run(fs);
    ++checks;
    if (p.chunkDirectlyRunable || !p.hasIncrementalState || p.hasBatchClosure) {
      recordFailure("incremental schema", "expected incremental-only");
    }
    const std::vector<std::pair<std::string, std::string>> expected = {
        {"win", "rolling_window"}, {"cum", "cumsum"}, {"pref", "share_prefix"},
        {"idx", "index_slope"}};
    for (const auto& [name, reason] : expected) {
      const auto* e = findEntry(p, name);
      ++checks;
      if (!e || e->kind != engine::StreamingKind::IncrementalState || e->reason != reason) {
        recordFailure(name, e ? e->reason : "missing");
      }
    }
  }

  // Batch closure: batch share, period alignment, duration window, time-axis slope.
  {
    std::vector<schema::ContinuousFeature> fs;
    auto batch = withOp("bs", "share");
    batch.scope = schema::ShareScope::Batch;
    fs.push_back(batch);
    fs.push_back(withOp("yoy", "yoy"));
    auto dur = withOp("dur", "rolling_mean");
    dur.window = schema::WindowSpec{};
    dur.window->kind = schema::WindowKind::Duration;
    fs.push_back(dur);
    auto ts = withOp("ts", "trend_slope");
    ts.slopeAxis = schema::SlopeAxis::Time;
    fs.push_back(ts);
    const auto p = run(fs);
    ++checks;
    if (!p.hasBatchClosure || p.chunkDirectlyRunable) recordFailure("closure schema", "expected batch closure");
    const std::vector<std::pair<std::string, std::string>> expected = {
        {"bs", "share_batch"}, {"yoy", "period_align"}, {"dur", "duration_window"},
        {"ts", "time_axis_slope"}};
    for (const auto& [name, reason] : expected) {
      const auto* e = findEntry(p, name);
      ++checks;
      if (!e || e->kind != engine::StreamingKind::BatchClosure || e->reason != reason) {
        recordFailure(name, e ? e->reason : "missing");
      }
    }
  }
}

static void processMemoryChecks() {
  const auto memory = platform::readProcessMemory();

  ++checks;
  if (!memory.available) {
    recordFailure("process memory available", "resident reading reported unavailable");
  }

  ++checks;
  if (memory.available && memory.rssBytes == 0) {
    recordFailure("process memory rss", "resident bytes reported as zero");
  }

  ++checks;
#if defined(__APPLE__)
  if (std::string(memory.source) != "mach") {
    recordFailure("process memory source", std::string("expected mach, got ") + memory.source);
  }
#elif defined(__linux__)
  if (std::string(memory.source) != "proc-status") {
    recordFailure("process memory source", std::string("expected proc-status, got ") + memory.source);
  }
#endif

  // Stage RSS deltas default to zero and are carried as signed byte deltas.
  engine::StageRssDelta rss;
  ++checks;
  if (rss.feature != 0 || rss.tensor != 0 || rss.run != 0) {
    recordFailure("stage rss default", "stage deltas should default to zero");
  }

  // Two back-to-back snapshots: a per-stage net delta is `after - before` and
  // stays representable as a signed byte count (the reading itself < 2^63).
  const auto memoryAfter = platform::readProcessMemory();
  if (memory.available && memoryAfter.available) {
    const auto delta = static_cast<std::int64_t>(memoryAfter.rssBytes) -
                       static_cast<std::int64_t>(memory.rssBytes);
    ++checks;
    if (delta < std::numeric_limits<std::int64_t>::min() ||
        delta > std::numeric_limits<std::int64_t>::max()) {
      recordFailure("stage rss delta range", "net delta exceeds int64 range");
    }
  }
}

static void expectMatrixEqual(const engine::FeatureMatrix& a, const engine::FeatureMatrix& b,
                              const std::string& label) {
  ++checks;
  if (a.rowCount() != b.rowCount()) {
    recordFailure(label, "row count mismatch");
    return;
  }
  for (std::size_t r = 0; r < a.rowCount(); ++r) {
    for (const auto& name : a.names) {
      ++checks;
      const double av = a.at(r, name);
      const double bv = b.at(r, name);
      if (std::isnan(av) != std::isnan(bv)) {
        recordFailure(label + ":" + name, "presence mismatch");
        continue;
      }
      if (!std::isnan(av) && std::fabs(av - bv) > 1e-9) {
        recordFailure(label + ":" + name, "value mismatch");
      }
    }
  }
}

static engine::FeatureMatrix runChunked(const engine::FeatureMatrix& ref,
                                        const schema::TabularSchema& schema,
                                        const std::vector<engine::RawRow>& rows,
                                        const std::vector<std::size_t>& chunks) {
  engine::StreamingFeatureEngine engine(schema, emptyVocabs);
  engine::FeatureMatrix out;
  out.names = ref.names;
  out.index = ref.index;
  std::size_t pos = 0;
  for (const std::size_t sz : chunks) {
    std::vector<engine::RawRow> part(rows.begin() + pos, rows.begin() + pos + sz);
    const auto m = engine.processChunk(part);
    // The host harness has no ORT stage; treat the chunk as successful and
    // promote the drafted state, mirroring the engine's commit-after-run path.
    engine.commitDraft();
    out.data.insert(out.data.end(), m.data.begin(), m.data.end());
    pos += sz;
  }
  return out;
}

static void expectStreamingReject(const std::string& continuous, const std::string& columns,
                                  const std::string& label) {
  ++checks;
  try {
    const auto schema = parseContinuousSchema(continuous, columns);
    engine::StreamingFeatureEngine engine(schema, emptyVocabs);
    engine.processChunk({});
    recordFailure(label, "did not throw");
  } catch (const TabularException& e) {
    checkCode(e, TabularErrorCode::ConfigInvalid, label);
  }
}

static void streamingEngineChecks() {
  // Sparse per-row records align to their true row in the columnar RawTable: a
  // column that first appears on a later row is not shifted onto earlier rows,
  // and a column that disappears mid-table then reappears keeps its row alignment.
  {
    const engine::RawTable table = {
      makeRow({{"a", engine::CellValue(1.0)}, {"c", engine::CellValue(1.0)}}),
      makeRow({{"a", engine::CellValue(2.0)}, {"b", engine::CellValue(100.0)}}),
      makeRow({{"a", engine::CellValue(3.0)}, {"b", engine::CellValue(200.0)}, {"c", engine::CellValue(2.0)}}),
    };
    auto missing = [&](std::size_t r, const std::string& col) {
      const auto* cell = table.find(r, col);
      ++checks;
      if (cell == nullptr || std::get_if<std::monostate>(cell) == nullptr) {
        recordFailure("sparse align missing", col + " row " + std::to_string(r) + " should be missing");
      }
    };
    auto present = [&](std::size_t r, const std::string& col, double expected) {
      const auto* cell = table.find(r, col);
      ++checks;
      if (cell == nullptr) {
        recordFailure("sparse align present", col + " row " + std::to_string(r) + " absent");
        return;
      }
      const auto* v = std::get_if<double>(cell);
      if (v == nullptr || std::abs(*v - expected) > 1e-9) {
        recordFailure("sparse align present", col + " row " + std::to_string(r) + " mismatch");
      }
    };
    present(0, "a", 1.0); present(1, "a", 2.0); present(2, "a", 3.0);
    missing(0, "b"); present(1, "b", 100.0); present(2, "b", 200.0);
    present(0, "c", 1.0); missing(1, "c"); present(2, "c", 2.0);
  }

  // Mixed stateless + incremental operators, no grouping. The one-shot batch
  // result is the reference; splitting the same rows into [1,2,3] chunks must
  // reproduce it cell-for-cell.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"x","op":"raw","source":["x"]},
          {"name":"y","op":"raw","source":["y"]},
          {"name":"diff","op":"difference","source":["x","y"]},
          {"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"none"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}},
          {"name":"rm","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
          {"name":"lo","op":"rolling_min","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
          {"name":"rv","op":"rolling_variance","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"},"varianceMode":"population"},{"name":"rp","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":3,"includeCurrent":false,"minPeriods":1,"insufficient":"missing"}},{"name":"sh","op":"share","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"prefix","aggregateMissing":"skip"}
        ])",
        R"(["x","y","diff","cs","rm","lo","rv","rp","sh"])");
    const std::vector<engine::RawRow> rows = {
        makeRow({{"x", engine::CellValue(10.0)}, {"y", engine::CellValue(5.0)}}),
        makeRow({{"x", engine::CellValue(20.0)}, {"y", engine::CellValue(10.0)}}),
        makeRow({{"x", engine::CellValue(30.0)}, {"y", engine::CellValue(15.0)}}),
        makeRow({{"x", engine::CellValue(40.0)}, {"y", engine::CellValue(20.0)}}),
        makeRow({{"x", engine::CellValue(50.0)}, {"y", engine::CellValue(25.0)}}),
        makeRow({{"x", engine::CellValue(60.0)}, {"y", engine::CellValue(30.0)}}),
    };
    const auto ref = engine::FeatureEngine(schema, emptyVocabs).compute(rows);
    const auto chunked = runChunked(ref, schema, rows, {1, 2, 3});
    expectMatrixEqual(ref, chunked, "mixed chunked parity");
  }

  // Grouped incremental features with interleaved regions; chunks [2,1,2].
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"x","op":"raw","source":["x"]},
          {"name":"cs","op":"cumsum","source":["x"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"reset":{"period":"none"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}},
          {"name":"rm","op":"rolling_mean","source":["x"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"window":{"kind":"rows","size":2,"includeCurrent":true,"minPeriods":1,"insufficient":"missing"}},
          {"name":"sh","op":"share","source":["x"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"prefix","aggregateMissing":"skip"}
        ])",
        R"(["x","cs","rm","sh"])");
    const std::vector<engine::RawRow> rows = {
        makeRow({{"x", engine::CellValue(10.0)}, {"region", engine::CellValue(std::string("A"))}}),
        makeRow({{"x", engine::CellValue(30.0)}, {"region", engine::CellValue(std::string("A"))}}),
        makeRow({{"x", engine::CellValue(20.0)}, {"region", engine::CellValue(std::string("B"))}}),
        makeRow({{"x", engine::CellValue(40.0)}, {"region", engine::CellValue(std::string("A"))}}),
        makeRow({{"x", engine::CellValue(10.0)}, {"region", engine::CellValue(std::string("B"))}}),
    };
    const auto ref = engine::FeatureEngine(schema, emptyVocabs).compute(rows);
    const auto chunked = runChunked(ref, schema, rows, {2, 1, 2});
    expectMatrixEqual(ref, chunked, "grouped chunked parity");
  }

  // Batch-closure and not-yet-ported operators reject at construction.
  {
    expectStreamingReject(
        R"([{"name":"sh","op":"share","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"denominatorAggregate":"sum","scope":"batch","aggregateMissing":"skip"}])",
        R"(["sh"])", "batch share rejected");

    expectStreamingReject(
        R"([{"name":"t","op":"trend_slope","source":["x"],"grouping":{"missingGroupPolicy":"missing"}}])",
        R"(["t"])", "trend_slope rejected");

    expectStreamingReject(
        R"([{"name":"yoy","op":"yoy","source":["x"],"grouping":{"missingGroupPolicy":"missing"}}])",
        R"(["yoy"])", "yoy rejected");

    expectStreamingReject(
        R"([{"name":"mom","op":"mom","source":["x"],"grouping":{"missingGroupPolicy":"missing"}}])",
        R"(["mom"])", "mom rejected");

    expectStreamingReject(
        R"([{"name":"d","op":"rolling_mean","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"window":{"kind":"duration","value":7,"unit":"day","direction":"trailing","closed":"both","includeCurrent":true,"minPeriods":1,"insufficient":"missing"}}])",
        R"(["d"])", "duration window rejected");
  }

  // resetStream drops carried state: after a reset the next chunk starts cold, so
  // the first row's cumsum is its own value rather than the prior running total.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"x","op":"raw","source":["x"]},
          {"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"none"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}
        ])",
        R"(["x","cs"])");
    engine::StreamingFeatureEngine engine(schema, emptyVocabs);
    const auto first = engine.processChunk({
        makeRow({{"x", engine::CellValue(10.0)}}),
        makeRow({{"x", engine::CellValue(20.0)}}),
    });
    engine.commitDraft();
    expectNear(requireFeature(first, 1, "cs"), 30.0, "pre-reset cumsum");
    engine.resetStream();
    const auto second = engine.processChunk({
        makeRow({{"x", engine::CellValue(50.0)}}),
        makeRow({{"x", engine::CellValue(60.0)}}),
    });
    engine.commitDraft();
    expectNear(requireFeature(second, 0, "cs"), 50.0, "post-reset cumsum cold start");
    expectNear(requireFeature(second, 1, "cs"), 110.0, "post-reset cumsum second");
  }

  // Uncommitted draft is discarded: a chunk that fails after feature resolution
  // must not advance the durable state, so re-running the same chunk starts cold
  // instead of double-counting the incremental aggregates.
  {
    const auto schema = parseContinuousSchema(
        R"([
          {"name":"x","op":"raw","source":["x"]},
          {"name":"cs","op":"cumsum","source":["x"],"grouping":{"missingGroupPolicy":"missing"},"reset":{"period":"none"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}
        ])",
        R"(["x","cs"])");
    engine::StreamingFeatureEngine engine(schema, emptyVocabs);
    engine.processChunk({
        makeRow({{"x", engine::CellValue(10.0)}}),
        makeRow({{"x", engine::CellValue(20.0)}}),
    });
    ++checks;
    if (engine.state().entryCount != 0) {
      recordFailure("draft discard state", "uncommitted draft must not advance durable state");
    }
    const auto retry = engine.processChunk({
        makeRow({{"x", engine::CellValue(10.0)}}),
        makeRow({{"x", engine::CellValue(20.0)}}),
    });
    expectNear(requireFeature(retry, 0, "cs"), 10.0, "retry cumsum cold first");
    expectNear(requireFeature(retry, 1, "cs"), 30.0, "retry cumsum cold second");
  }

  // Grouping-cardinality entry ceiling: new keys count, reused keys do not, and
  // reset clears the carried slots. The pure-logic limit check is pinned at its
  // boundary; the cap itself is a placeholder pending the on-device baseline.
  {
    const auto cap = engine::kMaxStreamGroupEntries;
    ++checks;
    if (!engine::streamEntryWithinLimit(cap - 1)) {
      recordFailure("stream entry limit boundary", "cap-1 should admit a new slot");
    }
    ++checks;
    if (engine::streamEntryWithinLimit(cap)) {
      recordFailure("stream entry limit cap", "cap should reject a new slot");
    }
    ++checks;
    if (engine::streamEntryWithinLimit(cap + 1)) {
      recordFailure("stream entry limit over", "cap+1 should reject a new slot");
    }

    const auto schema = parseContinuousSchema(
        R"([
          {"name":"x","op":"raw","source":["x"]},
          {"name":"cs","op":"cumsum","source":["x"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"reset":{"period":"none"},"includeCurrent":true,"missingBehavior":"skip_continue","missing":{"kind":"fixed","value":0.0}}
        ])",
        R"(["x","cs"])");
    engine::StreamingFeatureEngine engine(schema, emptyVocabs);
    engine.processChunk({
        makeRow({{"x", engine::CellValue(10.0)}, {"region", engine::CellValue(std::string("A"))}}),
        makeRow({{"x", engine::CellValue(20.0)}, {"region", engine::CellValue(std::string("B"))}}),
        makeRow({{"x", engine::CellValue(30.0)}, {"region", engine::CellValue(std::string("A"))}}),
    });
    engine.commitDraft();
    ++checks;
    if (engine.state().entryCount != 2) {
      recordFailure("stream entry count distinct", "A/B distinct keys should count 2");
    }
    engine.processChunk({
        makeRow({{"x", engine::CellValue(40.0)}, {"region", engine::CellValue(std::string("A"))}}),
    });
    engine.commitDraft();
    ++checks;
    if (engine.state().entryCount != 2) {
      recordFailure("stream entry count reused", "returning A must not add a slot");
    }
    engine.processChunk({
        makeRow({{"x", engine::CellValue(50.0)}, {"region", engine::CellValue(std::string("C"))}}),
    });
    engine.commitDraft();
    ++checks;
    if (engine.state().entryCount != 3) {
      recordFailure("stream entry count new key", "C should raise the count to 3");
    }
    engine.resetStream();
    ++checks;
    if (engine.state().entryCount != 0) {
      recordFailure("stream entry count reset", "resetStream should clear the carried slots");
    }
  }
}

static void lagChecks() {
  // Positional lag: row i reads row i-2; the first two rows are missing and fill
  // from the feature MissingSpec.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"amt","op":"raw","source":["amt"]},)"
        R"({"name":"lag2","op":"lag","source":["amt"],"lagSteps":2,"missing":{"kind":"fixed","value":-1.0}}])",
        R"(["amt","lag2"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"amt", engine::CellValue(10.0)}}),
      makeRow({{"amt", engine::CellValue(20.0)}}),
      makeRow({{"amt", engine::CellValue(30.0)}}),
    });
    expectNear(requireFeature(rows, 0, "lag2"), -1.0, "lag underflow fills");
    expectNear(requireFeature(rows, 1, "lag2"), -1.0, "lag underflow second row");
    expectNear(requireFeature(rows, 2, "lag2"), 10.0, "lag two steps back");
  }

  // Default offset is one step; no MissingSpec leaves the slot absent.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"amt","op":"raw","source":["amt"]},)"
        R"({"name":"lag1","op":"lag","source":["amt"]}])",
        R"(["amt","lag1"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"amt", engine::CellValue(5.0)}}),
      makeRow({{"amt", engine::CellValue(7.0)}}),
    });
    ++checks;
    if (rows.has(0, "lag1")) recordFailure("lag1 default underflow", "row 0 must stay absent");
    expectNear(requireFeature(rows, 1, "lag1"), 5.0, "lag1 default one step");
  }

  // Grouped lag never crosses a group boundary: B's first row is missing.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"amt","op":"raw","source":["amt"]},)"
        R"({"name":"lag1","op":"lag","source":["amt"],"grouping":{"groupBy":["region"],"missingGroupPolicy":"missing"},"missing":{"kind":"fixed","value":-9.0}}])",
        R"(["amt","lag1"])");
    const auto rows = engine::FeatureEngine(schema, emptyVocabs).compute({
      makeRow({{"amt", engine::CellValue(1.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"amt", engine::CellValue(2.0)}, {"region", engine::CellValue(std::string("A"))}}),
      makeRow({{"amt", engine::CellValue(3.0)}, {"region", engine::CellValue(std::string("B"))}}),
      makeRow({{"amt", engine::CellValue(4.0)}, {"region", engine::CellValue(std::string("B"))}}),
    });
    expectNear(requireFeature(rows, 1, "lag1"), 1.0, "grouped lag inside A");
    expectNear(requireFeature(rows, 2, "lag1"), -9.0, "grouped lag B boundary");
    expectNear(requireFeature(rows, 3, "lag1"), 3.0, "grouped lag inside B");
  }

  // lagSteps must be a positive integer; lag takes exactly one dependency.
  expectSchemaCode(
      R"({"task":"regression","features":{"continuous":[{"name":"l","op":"lag","source":["a"],"lagSteps":0}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["l"]}],"output":{"task":"regression","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "lag lagSteps zero");
  expectSchemaCode(
      R"({"task":"regression","features":{"continuous":[{"name":"l","op":"lag","source":["a","b"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["l"]}],"output":{"task":"regression","name":"y","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "lag two dependencies");

  // A lag feature closes over the sequence, so the streaming gate rejects it.
  {
    const auto schema = parseContinuousSchema(
        R"([{"name":"amt","op":"raw","source":["amt"]},)"
        R"({"name":"lag1","op":"lag","source":["amt"]}])",
        R"(["amt","lag1"])");
    const auto policy = engine::classifyStreaming(schema);
    ++checks;
    bool sawClosure = false;
    for (const auto& feature : policy.features) {
      if (feature.name == "lag1" && feature.kind == engine::StreamingKind::BatchClosure &&
          feature.reason == "sequence_lag") {
        sawClosure = true;
      }
    }
    if (!sawClosure) recordFailure("lag streaming gate", "lag must classify as batch closure");
  }
}

// §16.4.7 per-step layout: rank-2 [(N*L), F] binding, L steps aggregated back to
// one horizon row, direct-only and dynamic-batch-only.
static void perStepChecks() {
  const char* kPerStepSchema =
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,
"inputLayout":"perStep","stepAggregation":"mean",
"features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})";

  {
    ++checks;
    try {
      const auto schema = schema::parseSchema(kPerStepSchema, "schema.json");
      if (schema.inputLayout != schema::TabularSchema::InputLayout::PerStep ||
          schema.stepAggregation != schema::TabularSchema::StepAggregation::Mean) {
        recordFailure("perStep schema", "inputLayout / stepAggregation mismatch");
      }
    } catch (const TabularException& e) {
      recordFailure("perStep schema valid", e.what());
    }
  }

  // The aggregation defaults to the last step when the key is omitted.
  {
    ++checks;
    try {
      const auto schema = schema::parseSchema(
          R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,
"inputLayout":"perStep",
"features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
          "schema.json");
      if (schema.stepAggregation != schema::TabularSchema::StepAggregation::Last) {
        recordFailure("perStep default aggregation", "stepAggregation did not default to last");
      }
    } catch (const TabularException& e) {
      recordFailure("perStep default aggregation", e.what());
    }
  }

  // stepAggregation is meaningless without the per-step layout.
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,
"stepAggregation":"mean",
"features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",2,1],"columns":["f0"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "stepAggregation without perStep");

  // Recursive advances one window per forward, so it has no per-step batch.
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,
"multiStep":"recursive","feedbackColumn":"y","inputLayout":"perStep",
"features":{"continuous":[{"name":"ylag","op":"lag","source":["y"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["ylag"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "recursive perStep");

  // A per-step model multiplies the batch by L at run time: a fixed batch extent
  // cannot coexist with it.
  {
    auto schema = schema::parseSchema(kPerStepSchema, "schema.json");
    core::ModelMetadata metadata;
    metadata.inputs.push_back(tensorInfo("input", core::DType::Float32, {4, 1}));
    metadata.outputs.push_back(tensorInfo("out", core::DType::Float32, {4, 2}));
    ++checks;
    try {
      engine::resolveContract(schema, metadata);
      recordFailure("perStep static batch", "did not reject perStep with a static batch");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::ModelContractMismatch, "perStep static batch");
    }
  }
}

static void forecastModeChecks() {
  const char* kRecursiveSchema =
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,"target":"y",
"multiStep":"recursive","feedbackColumn":"y","knownFutureColumns":["f0"],
"features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]},{"name":"ylag","op":"lag","source":["y"]},{"name":"f0lag","op":"lag","source":["f0"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",2,3],"columns":["f0","ylag","f0lag"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})";

  // Recursive schema parses through, with the feedback / future-known modes.
  {
    ++checks;
    try {
      const auto schema = schema::parseSchema(kRecursiveSchema, "schema.json");
      ++checks;
      if (schema.multiStep != schema::TabularSchema::MultiStep::Recursive ||
          !schema.feedbackColumn || *schema.feedbackColumn != "y" ||
          schema.knownFutureColumns.size() != 1 || schema.knownFutureColumns[0] != "f0") {
        recordFailure("recursive schema fields", "multiStep/feedbackColumn/knownFuture mismatch");
      }
    } catch (const TabularException& e) {
      recordFailure("recursive schema valid", e.what());
    }
  }

  // A recursive schema must declare every horizon-unknown column: dropping the
  // knownFutureColumns entry for f0 leaves its future values undefined.
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,
"multiStep":"recursive","feedbackColumn":"y",
"features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]},{"name":"y","op":"raw","source":["y"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",2,2],"columns":["f0","y"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "recursive undeclared future column");

  // The window's last row is the horizon row and holds no observed feedback yet:
  // a raw read of the feedbackColumn is rejected, a lag on it is accepted.
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,
"multiStep":"recursive","feedbackColumn":"y",
"features":{"continuous":[{"name":"y","op":"raw","source":["y"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",2,1],"columns":["y"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "recursive raw feedbackColumn");
  {
    ++checks;
    try {
      const auto schema = schema::parseSchema(
          R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,
"multiStep":"recursive","feedbackColumn":"y",
"features":{"continuous":[{"name":"ylag","op":"lag","source":["y"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",2,1],"columns":["ylag"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
          "schema.json");
      if (schema.continuous.size() != 1 || schema.continuous[0].op != "lag") {
        recordFailure("recursive lag feedback", "lag feature not parsed");
      }
    } catch (const TabularException& e) {
      recordFailure("recursive lag feedback", e.what());
    }
  }


  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,"multiStep":"recursive",
"features":{"continuous":[{"name":"y","op":"raw","source":["y"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",2,1],"columns":["y"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "recursive without feedbackColumn");
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,"multiStep":"recursive","feedbackColumn":"y","windowing":"passthrough",
"features":{"continuous":[{"name":"y","op":"raw","source":["y"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",2,1],"columns":["y"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "recursive with passthrough");

  // Direct runs reject the recursive-only fields, and passthrough fixes stride 1.
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,"feedbackColumn":"y",
"features":{"continuous":[{"name":"y","op":"raw","source":["y"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",2,1],"columns":["y"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "direct with feedbackColumn");
  expectSchemaCode(
      R"({"task":"forecasting","timeColumn":"t","windowLength":2,"horizon":2,"windowing":"passthrough","stride":2,
"features":{"continuous":[{"name":"y","op":"raw","source":["y"]}]},
"inputs":[{"name":"input","dtype":"float32","shape":["N",2,1],"columns":["y"]}],
"output":{"task":"forecasting","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "passthrough with stride");

  // The new mode keys are forecasting-only.
  expectSchemaCode(
      R"({"task":"regression","inputLayout":"flattened","features":{"continuous":[{"name":"y","op":"raw","source":["y"]}]},"inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["y"]}],"output":{"task":"regression","name":"out","dtype":"float32","kind":"regression","activation":"identity"}})",
      TabularErrorCode::ConfigInvalid, "regression carries inputLayout");

  // Passthrough window starts: consecutive blocks only, partial blocks rejected.
  {
    const auto starts = engine::forecastingPassthroughStarts(6, 3);
    ++checks;
    if (starts.size() != 2 || starts[0] != 0 || starts[1] != 3) {
      recordFailure("passthrough starts", "T=6 L=3 must yield {0,3}");
    }
    ++checks;
    try {
      engine::forecastingPassthroughStarts(7, 3);
      recordFailure("passthrough partial block", "T=7 L=3 must throw");
    } catch (const TabularException& e) {
      checkCode(e, TabularErrorCode::SeriesShapeInvalid, "passthrough partial block");
    }
  }
}


// §16.4.13: the XNNPACK dynamic-batch gate must key on the provider this device
// actually enables. The cases that matter are the ones a device cannot stage on
// demand: "requested but unavailable" has to stay admitted (core falls back to
// CPU), and a name that merely contains "xnnpack" is not this EP.
static core::ProviderInfo providerInfo(std::string name, bool available) {
  core::ProviderInfo info;
  info.name = std::move(name);
  info.available = available;
  return info;
}

static void providerGateChecks() {
  using package::isXnnpackProviderName;
  using package::refuseXnnpackDynamicBatch;

  const char* accepted[] = {"xnnpack", "XNNPACK", "Xnnpack",
                            "XNNPACKExecutionProvider", "xnnpackexecutionprovider",
                            "XnnpackExecutionProvider"};
  for (const char* name : accepted) {
    ++checks;
    if (!isXnnpackProviderName(name)) recordFailure("gate/xnn-name", std::string("expected match for ") + name);
  }
  const char* rejected[] = {"", "cpu", "CPUExecutionProvider", "nnapi", "NnapiExecutionProvider",
                            "xnnpack_custom", "XNNPACKExecutionProviderCustom",
                            "xnnpack execution provider", "\xffnnpack", "\xc3\xa9xnnpack"};
  for (const char* name : rejected) {
    ++checks;
    if (isXnnpackProviderName(name)) recordFailure("gate/xnn-name", std::string("expected no match for ") + name);
  }

  auto expectDecision = [](bool dynamicBatch, const core::ProviderInfo& info, bool want,
                           const std::string& label) {
    ++checks;
    const bool got = refuseXnnpackDynamicBatch(dynamicBatch, info);
    if (got != want) {
      recordFailure("gate/decision",
                    label + ": expected " + (want ? "refuse" : "admit") + " but got " +
                        (got ? "refuse" : "admit"));
    }
  };
  expectDecision(true, providerInfo("XNNPACKExecutionProvider", true), true,
                 "dynamic batch + xnnpack available");
  expectDecision(false, providerInfo("XNNPACKExecutionProvider", true), false,
                 "static batch + xnnpack available");
  // The case no device here can stage: requested, probed unavailable, core would
  // run it on CPU -- a dynamic-batch model must stay admitted.
  expectDecision(true, providerInfo("XNNPACKExecutionProvider", false), false,
                 "dynamic batch + xnnpack unavailable (CPU fallback)");
  expectDecision(true, providerInfo("CPUExecutionProvider", true), false,
                 "dynamic batch + explicit CPU");
  expectDecision(true, providerInfo("NnapiExecutionProvider", true), false,
                 "dynamic batch + nnapi");
  expectDecision(true, providerInfo("XNNPACKExecutionProviderCustom", true), false,
                 "dynamic batch + non-canonical xnnpack-ish name");
}


// §11.4 part ③: the manifest-carried model-level activation estimate. Absence is
// "unknown" (present == false), and every field that is present must be valid —
// a silently ignored typo would otherwise turn an estimate into a missing one.
static std::string manifestWithPart3(const std::string& body) {
  return std::string(R"({"schemaRevision":"v1",)") +
         R"("schemaSha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",)" +
         R"("modelSha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",)" +
         R"("usesFutureRows":false,"assets":{},"part3Estimate":)" + body + "}";
}

static void part3ManifestChecks() {
  auto parsed = package::parseManifest(
      manifestWithPart3(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row",)"
                        R"("bytesPerRow":3216,"fixedBytes":0})"),
      "manifest.json");
  ++checks;
  if (!parsed.part3Estimate.present ||
      parsed.part3Estimate.kind != schema::Part3Estimate::Kind::PerRow ||
      parsed.part3Estimate.version != 1 ||
      parsed.part3Estimate.method != "onnx-live-tensor-v1" ||
      parsed.part3Estimate.bytesPerRow != 3216 || parsed.part3Estimate.fixedBytes != 0) {
    recordFailure("part3 per-row parse", "per-row estimate did not parse as recorded");
  }

  // The other term defaults to 0, so a purely linear estimate stays short.
  parsed = package::parseManifest(manifestWithPart3(
      R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRow":8})"),
      "manifest.json");
  ++checks;
  if (!parsed.part3Estimate.present || parsed.part3Estimate.fixedBytes != 0) {
    recordFailure("part3 fixedBytes default", "omitted fixedBytes should default to 0");
  }

  // A static export shape carries one fixed value and no row term.
  parsed = package::parseManifest(
      manifestWithPart3(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"fixed",)"
                        R"("fixedBytes":1048576})"),
      "manifest.json");
  ++checks;
  if (!parsed.part3Estimate.present ||
      parsed.part3Estimate.kind != schema::Part3Estimate::Kind::Fixed ||
      parsed.part3Estimate.fixedBytes != 1048576 || parsed.part3Estimate.bytesPerRow != 0) {
    recordFailure("part3 fixed parse", "fixed estimate did not parse as recorded");
  }

  // Missing and explicit null both mean "unknown", not zero.
  parsed = package::parseManifest(kValidManifest, "manifest.json");
  ++checks;
  if (parsed.part3Estimate.present) {
    recordFailure("part3 absent", "a manifest without the field must report unknown");
  }
  parsed = package::parseManifest(manifestWithPart3("null"), "manifest.json");
  ++checks;
  if (parsed.part3Estimate.present) {
    recordFailure("part3 null", "an explicit null must report unknown");
  }

  const auto rejects = [](const std::string& body, const std::string& label) {
    expectManifestCode(manifestWithPart3(body), TabularErrorCode::ManifestInvalid, label);
  };
  rejects(R"({"version":2,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRow":64})",
          "part3 unsupported version");
  rejects(R"({"version":1,"method":"scratch-guess-v0","kind":"per-row","bytesPerRow":64})",
          "part3 unsupported method");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-chunk","bytesPerRow":64})",
          "part3 unknown kind");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row"})",
          "part3 missing bytesPerRow");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"fixed"})",
          "part3 missing fixedBytes");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRow":-64})",
          "part3 negative bytesPerRow");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRow":64.5})",
          "part3 fractional bytesPerRow");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRow":1e6})",
          "part3 exponent bytesPerRow");
  rejects(
      R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRow":99999999999999999999999})",
      "part3 overflow bytesPerRow");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRow":64,)"
          R"("fixedBytes":-1})",
          "part3 negative fixedBytes");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"fixed",)"
          R"("fixedBytes":1024,"bytesPerRow":64})",
          "part3 row term on fixed kind");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRows":64})",
          "part3 misspelled field");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRow":"64"})",
          "part3 string bytesPerRow");
  rejects(R"({"version":1,"method":"onnx-live-tensor-v1","kind":"per-row","bytesPerRow":64,)"
          R"("extra":1})",
          "part3 unknown field");
  rejects(R"([1,2,3])", "part3 not an object");
}

// §11.4 part ③ admission math: peak = fixedBytes + bytesPerRow × effectiveRows,
// checked, against the provisional per-tier ceiling. The KNN / SVC pair is the
// motivating case: the same schema caps admit both, but their activation cost
// differs by 134× (3216 vs 24 B/row on the current fixtures), so only the
// model-level coefficient can separate them.
static void part3AdmissionChecks() {
  const auto& low = engine::limitsForTier(engine::MemoryTier::Low);
  const auto& high = engine::limitsForTier(engine::MemoryTier::High);

  schema::Part3Estimate knn;
  knn.present = true;
  knn.version = 1;
  knn.method = "onnx-live-tensor-v1";
  knn.kind = schema::Part3Estimate::Kind::PerRow;
  knn.bytesPerRow = 3216;

  // 24 B/row is the measured coefficient of the SVC fixture (part3-baseline.json),
  // not a round test value: the KNN/SVC contrast only traces back to the baseline
  // if the test charges the numbers the baseline actually recorded.
  schema::Part3Estimate svc = knn;
  svc.bytesPerRow = 24;

  // KNN at the row cap would need ~3 GB of activations and is rejected; a small
  // batch of the same model still runs.
  auto admission = engine::part3Admission(1'000'000, knn, low);
  ++checks;
  if (!admission.estimated || admission.withinLimit) {
    recordFailure("part3 knn large rejected", "3216 B/row at 1M rows must exceed the ceiling");
  }
  ++checks;
  if (admission.bytes != std::size_t(3216) * 1'000'000) {
    recordFailure("part3 knn bytes", "estimate should be bytesPerRow × rows");
  }
  ++checks;
  if (!engine::part3Admission(10'000, knn, low).withinLimit) {
    recordFailure("part3 knn small admitted", "32 MB of activations should be admitted");
  }
  // SVC shares the schema caps and stays admitted at the same scale.
  ++checks;
  if (!engine::part3Admission(1'000'000, svc, low).withinLimit) {
    recordFailure("part3 svc same scale", "24 B/row at 1M rows should stay admitted");
  }

  // No coefficient: the gate reports unknown and changes nothing.
  schema::Part3Estimate absent;
  admission = engine::part3Admission(1'000'000, absent, low);
  ++checks;
  if (admission.estimated || !admission.withinLimit || admission.bytes != 0) {
    recordFailure("part3 absent neutral", "a missing estimate must not gate or charge bytes");
  }

  // Fixed export shape: fixedBytes only, no row scaling.
  schema::Part3Estimate fixed;
  fixed.present = true;
  fixed.version = 1;
  fixed.method = "onnx-live-tensor-v1";
  fixed.kind = schema::Part3Estimate::Kind::Fixed;
  fixed.fixedBytes = 8u << 20;
  ++checks;
  if (!engine::part3Admission(4, fixed, low).withinLimit ||
      engine::part3Admission(4, fixed, low).bytes != fixed.fixedBytes) {
    recordFailure("part3 fixed admitted", "8 MB fixed estimate should admit at any batch");
  }
  fixed.fixedBytes = 200u << 20;
  ++checks;
  if (engine::part3Admission(4, fixed, low).withinLimit) {
    recordFailure("part3 fixed rejected", "200 MB fixed estimate must exceed a 96 MB ceiling");
  }

  // Overflow fails closed: bytesPerRow × rows wraps into a small number, and the
  // fixed term can also overflow the sum.
  schema::Part3Estimate huge = knn;
  huge.bytesPerRow = std::numeric_limits<std::size_t>::max();
  admission = engine::part3Admission(2, huge, low);
  ++checks;
  if (!admission.overflow || admission.withinLimit) {
    recordFailure("part3 product overflow", "wrapping bytesPerRow × rows must fail closed");
  }
  huge = knn;
  huge.fixedBytes = std::numeric_limits<std::size_t>::max();
  huge.bytesPerRow = 1;
  admission = engine::part3Admission(1, huge, low);
  ++checks;
  if (!admission.overflow || admission.withinLimit) {
    recordFailure("part3 sum overflow", "wrapping fixedBytes + row term must fail closed");
  }

  // Tier independence: an estimate between the two ceilings separates Low/Mid from
  // High without touching the placeholder row/result caps.
  schema::Part3Estimate middle = knn;
  middle.bytesPerRow = 120u << 20;
  ++checks;
  if (engine::part3Admission(1, middle, low).withinLimit ||
      !engine::part3Admission(1, middle, high).withinLimit) {
    recordFailure("part3 tier split", "120 MB should fail the low ceiling and pass the high one");
  }

  // Effective batch dimension: rows for regular tasks, derived windows for
  // forecasting, N × L for the per-step layout.
  const auto schema = [](const char* json) {
    return schema::parseSchema(json, "schema.json");
  };
  const auto classification = schema(kValidClassificationSchema);
  const auto sequence = schema(
      R"({"task":"forecasting","timeColumn":"t","windowLength":10,"horizon":2,"stride":1,)"
      R"("target":"y","features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},)"
      R"("inputs":[{"name":"input","dtype":"float32","shape":["N",10,1],"columns":["f0"]}],)"
      R"("output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression",)"
      R"("activation":"identity"}})");
  const auto perStep = schema(
      R"({"task":"forecasting","timeColumn":"t","windowLength":10,"horizon":2,"stride":1,)"
      R"("inputLayout":"perStep","target":"y",)"
      R"("features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},)"
      R"("inputs":[{"name":"input","dtype":"float32","shape":["N",1],"columns":["f0"]}],)"
      R"("output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression",)"
      R"("activation":"identity"}})");
  const auto passthrough = schema(
      R"({"task":"forecasting","timeColumn":"t","windowLength":10,"horizon":2,)"
      R"("windowing":"passthrough","stride":1,"target":"y",)"
      R"("features":{"continuous":[{"name":"f0","op":"raw","source":["f0"]}]},)"
      R"("inputs":[{"name":"input","dtype":"float32","shape":["N",10,1],"columns":["f0"]}],)"
      R"("output":{"task":"forecasting","name":"y","dtype":"float32","kind":"regression",)"
      R"("activation":"identity"}})");
  ++checks;
  {
    std::size_t rows = 0;
    if (!engine::part3EffectiveRows(1234, classification, rows) || rows != 1234) {
      recordFailure("part3 effective rows regular", "a row task must use the row count");
    }
  }
  ++checks;
  {
    std::size_t rows = 0;
    if (!engine::part3EffectiveRows(100, sequence, rows) || rows != 91) {
      recordFailure("part3 effective rows forecast", "100 rows of L=10 must derive 91 windows");
    }
  }
  ++checks;
  {
    std::size_t rows = 0;
    if (!engine::part3EffectiveRows(100, perStep, rows) || rows != 910) {
      recordFailure("part3 effective rows per-step", "per-step must charge windows × L rows");
    }
  }
  // Passthrough cuts non-overlapping blocks, so its slide is L: 25 rows hold 2 blocks,
  // not the 16 windows the `stride` arithmetic would derive.
  ++checks;
  {
    std::size_t rows = 0;
    if (!engine::part3EffectiveRows(25, passthrough, rows) || rows != 2) {
      recordFailure("part3 effective rows passthrough", "passthrough must slide by L, not by stride");
    }
  }

  // Streaming forecasting charges the windows the chunk closes, tail included. A
  // 2-row chunk on a 9-row tail closes 2 windows; re-deriving from the 2 rows would
  // yield 0 and let the forward through uncharged.
  ++checks;
  {
    std::size_t rows = 0;
    if (!engine::part3WindowEffectiveRows(2, sequence, rows) || rows != 2) {
      recordFailure("part3 stream windows sequence", "2 closed windows must charge 2 rows");
    }
  }
  ++checks;
  {
    std::size_t rows = 0;
    if (!engine::part3WindowEffectiveRows(2, perStep, rows) || rows != 20) {
      recordFailure("part3 stream windows per-step", "2 windows × L=10 must charge 20 rows");
    }
  }
  ++checks;
  {
    std::size_t rows = 0;
    if (engine::part3WindowEffectiveRows(std::numeric_limits<std::size_t>::max(), perStep, rows)) {
      recordFailure("part3 stream windows overflow", "windows × L must fail closed on overflow");
    }
  }

  // A chunk that closes no window runs no forward, so it charges nothing even when the
  // model exports a static batch: the fixed batch must not be billed for a cursor-only
  // advance, and an oversized fixedBytes must not reject a batch that never runs.
  ++checks;
  {
    const auto charge = engine::part3StreamWindowCharge(0, sequence, false, 4);
    if (charge.charged || charge.overflow || charge.effectiveRows != 0) {
      recordFailure("part3 zero windows static", "no window closed must charge nothing");
    }
  }
  ++checks;
  {
    const auto charge = engine::part3StreamWindowCharge(0, sequence, true, 0);
    if (charge.charged || charge.overflow) {
      recordFailure("part3 zero windows dynamic", "no window closed must charge nothing");
    }
  }
  ++checks;
  {
    const auto charge = engine::part3StreamWindowCharge(1, sequence, false, 4);
    if (!charge.charged || charge.effectiveRows != 4) {
      recordFailure("part3 windows static batch",
                    "a closing chunk on a static model must charge the exported batch K");
    }
  }
  ++checks;
  {
    const auto charge = engine::part3StreamWindowCharge(2, perStep, true, 0);
    if (!charge.charged || charge.overflow || charge.effectiveRows != 20) {
      recordFailure("part3 windows per-step charge", "2 windows × L=10 must charge 20 rows");
    }
  }
  ++checks;
  {
    const auto charge =
        engine::part3StreamWindowCharge(std::numeric_limits<std::size_t>::max(), perStep, true, 0);
    if (!charge.charged || !charge.overflow) {
      recordFailure("part3 windows overflow charge", "windows × L overflow must fail closed");
    }
  }
}

int main() {
  validSamplesParse();
  schemaRejections();
  manifestRejections();
  contractDtypeRejection();
  contractQuantRejection();
  contractRejections();
  valueCastChecks();
  codecRoundTripChecks();
  featureEngineChecks();
  vocabLookupChecks();
  dagChecks();
  timeShareChecks();
  windowChecks();
  periodChecks();
  historyChecks();
  futureRowsChecks();
  timezoneChecks();
  dstResolutionChecks();
  dateFormatTemplateChecks();
  isoDateTimeEdgeChecks();
  isoStrictChecks();
  templateDateOnlyChecks();
  templateOffsetChecks();
  providerConsistencyChecks();
  forecastingChecks();
  lagChecks();
  perStepChecks();
  forecastModeChecks();
  outputReaderChecks();
  part3ManifestChecks();
  part3AdmissionChecks();
  batchLimitChecks();
  inputLimitChecks();
  resultLimitChecks();
  budgetTierChecks();
  fixedEstimateChecks();
  residentEstimateChecks();
  zonefileHistoryAndFooterChecks();
  footerFailClosedChecks();
  tzdbRealRuleChecks();
  containmentPathChecks();
  materializedDirChecks();
  stateMachineChecks();
  envelopeContractChecks();
  invalidTimeContextChecks();
  streamingPolicyChecks();
  providerGateChecks();
  streamingEngineChecks();
  processMemoryChecks();

  std::printf("parser/contract tests: %d checks, %d failures\n", checks, failures);
  return failures == 0 ? 0 : 1;
}
