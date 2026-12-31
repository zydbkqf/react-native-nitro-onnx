#pragma once

#include <cstdint>
#include <optional>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
  // Forecasting multi-step vector, one entry per horizon step (§16.4).
  std::vector<double> forecastValues;
  // Series id a grouped forecasting window came from (§16.4.6); unset on every
  // non-grouped run.
  std::optional<std::string> sequenceId;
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

// One raw boundary row before feature resolution: source column -> cell. Kept
// only as the compatibility bridge for host tests and the current session layer;
// the engine consumes the columnar RawTable below, not a per-row map vector.
using RawRow = std::unordered_map<std::string, CellValue>;

// Columnar raw batch before feature resolution: source column -> cell vector
// ordered by row. Column names live once per batch; each column is a contiguous
// vector, so there is no per-row map node and no per-cell string key on the
// internal access path. A missing cell is held as `monostate` (missing).
struct RawTable {
  std::size_t rowCount = 0;
  std::unordered_map<std::string, std::vector<CellValue>> columns;

  RawTable() = default;

  // Compatibility bridges: callers still building per-row RawRows (host tests,
  // the current session bridge) materialize the columnar vectors once here.
  RawTable(const std::vector<RawRow>& rows) { assign(rows); }
  RawTable(std::initializer_list<RawRow> rows) { assign(std::vector<RawRow>(rows)); }

  std::size_t size() const noexcept { return rowCount; }
  bool empty() const noexcept { return rowCount == 0; }

  // Returns the cell at `row`/`column`, or nullptr when absent (missing).
  const CellValue* find(std::size_t row, const std::string& column) const {
    const auto it = columns.find(column);
    if (it == columns.end() || row >= it->second.size()) return nullptr;
    return &it->second[row];
  }

  void assign(const std::vector<RawRow>& rows) {
    rowCount = rows.size();
    columns.clear();
    for (const auto& row : rows) {
      for (const auto& kv : row) columns.emplace(kv.first, std::vector<CellValue>{});
    }
    for (auto& kv : columns) kv.second.resize(rowCount);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      for (auto& kv : columns) {
        const auto it = rows[i].find(kv.first);
        kv.second[i] = (it == rows[i].end()) ? CellValue(std::monostate{}) : it->second;
      }
    }
  }

  // Concatenate `head` then `tail` into one columnar table; columns are the
  // union, missing cells filled with monostate.
  static RawTable concat(const RawTable& head, const RawTable& tail) {
    RawTable out;
    out.rowCount = head.rowCount + tail.rowCount;
    const CellValue missing{std::monostate{}};
    std::unordered_set<std::string> names;
    for (const auto& kv : head.columns) names.insert(kv.first);
    for (const auto& kv : tail.columns) names.insert(kv.first);
    for (const auto& name : names) {
      std::vector<CellValue> vec;
      vec.reserve(out.rowCount);
      const auto h = head.columns.find(name);
      const auto t = tail.columns.find(name);
      for (std::size_t i = 0; i < head.rowCount; ++i) {
        vec.push_back(h == head.columns.end() ? missing : h->second[i]);
      }
      for (std::size_t i = 0; i < tail.rowCount; ++i) {
        vec.push_back(t == tail.columns.end() ? missing : t->second[i]);
      }
      out.columns.emplace(name, std::move(vec));
    }
    return out;
  }
};

// Assembles one dense [N, F] input view per declared InputBinding. The scratch
// buffers hold the borrowed bytes the TensorView references, so they must stay
// alive and unchanged until the run returns (§13). The boundary dtype follows
// the schema declaration: float32, float16, int8/uint8 quantization, plus an
// int32/int64 plain integer index for category-id / lookup binding.
//
// Throws FEATURE_INVALID when a declared column has no resolved value for a row
// or its value is not a valid integer index, and NON_FINITE_VALUE when a
// resolved value is not finite.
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
