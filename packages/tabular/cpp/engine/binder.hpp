#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include "engine/cell.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"
#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::engine {

namespace core = ::nitro_onnx::core;

// One model prediction, mirroring the TS TabularPrediction union (§9.1).
// `classification` selects which fields are populated.
struct Prediction {
  bool classification = false;
  std::string label;
  int classIndex = -1;
  std::vector<double> probabilities;
  double value = 0.0;
};

// Flat per-batch resolved feature matrix: row-major [N, F] doubles. A slot left
// unresolved (missing) holds NaN. The name -> index table is built once at load,
// so the engine keeps no per-row map node and no per-cell string key.
struct FeatureMatrix {
  std::vector<std::string> names;
  std::unordered_map<std::string, std::size_t> index;
  std::vector<double> data;  // rows.size() * names.size(); NaN = missing

  std::size_t width() const noexcept { return names.size(); }

  std::size_t rowCount() const noexcept {
    return names.empty() ? 0 : data.size() / names.size();
  }

  bool has(std::size_t row, const std::string& name) const {
    return !std::isnan(at(row, name));
  }

  double at(std::size_t row, const std::string& name) const {
    const auto it = index.find(name);
    if (it == index.end()) return std::numeric_limits<double>::quiet_NaN();
    return data[row * names.size() + it->second];
  }

  double at(std::size_t row, std::size_t col) const noexcept {
    return data[row * names.size() + col];
  }

  void set(std::size_t row, const std::string& name, double value) {
    const auto it = index.find(name);
    if (it != index.end()) data[row * names.size() + it->second] = value;
  }

  void set(std::size_t row, std::size_t col, double value) noexcept {
    data[row * names.size() + col] = value;
  }
};

// One raw boundary row before feature resolution: source column -> cell.
using RawRow = std::unordered_map<std::string, CellValue>;

// Assembles one dense [N, F] input view per declared InputBinding. The scratch
// buffers hold the borrowed bytes the TensorView references, so they must stay
// alive and unchanged until the run returns (§13). The boundary dtype follows
// the schema declaration: float32, float16, int8 or uint8; int8/uint8 carry the
// schema-declared scale / zero-point quantization parameters.
//
// Throws FEATURE_INVALID when a declared column has no resolved value for a row,
// and NON_FINITE_VALUE when a resolved value is not finite.
std::vector<core::TensorView> buildInputs(const schema::TabularSchema& schema,
                                          const FeatureMatrix& rows,
                                          std::vector<std::vector<std::uint8_t>>& scratch);

// Reads the model output into predictions, applying the declared activation
// (identity / sigmoid / softmax) and schema label mapping. Validates finite
// values, probability range [0,1] and the multi-class probability sum; a
// violation throws OUT_OF_RANGE_OUTPUT (§8.2.3). `expectedRows` is the input
// batch size; the output batch axis must match it.
std::vector<Prediction> readOutputs(const schema::OutputBinding& output, const core::Tensor& tensor,
                                    std::size_t expectedRows);

}  // namespace nitro::onnx::tabular::engine
