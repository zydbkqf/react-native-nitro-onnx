#pragma once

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

// Per-row resolved feature values: feature name -> scalar. The feature-calculation
// layer (M2) fills this map; the binder only maps it onto model inputs.
using FeatureRow = std::unordered_map<std::string, double>;

// One raw boundary row before feature resolution: source column -> cell.
using RawRow = std::unordered_map<std::string, CellValue>;

// Assembles one dense [N, F] input view per declared InputBinding. The scratch
// buffers hold the borrowed bytes the TensorView references, so they must stay
// alive and unchanged until the run returns (§13). M1 produces float32
// inputs; other dtypes follow the §8.1.2 cast whitelist in a later phase.
//
// Throws FEATURE_INVALID when a declared column has no resolved value for a row,
// and NON_FINITE_VALUE when a resolved value is not finite.
std::vector<core::TensorView> buildInputs(const schema::TabularSchema& schema,
                                          const std::vector<FeatureRow>& rows,
                                          std::vector<std::vector<float>>& scratch);

// Reads the model output into predictions, applying the declared activation
// (identity / sigmoid / softmax) and schema label mapping. Validates finite
// values, probability range [0,1] and the multi-class probability sum; a
// violation throws OUT_OF_RANGE_OUTPUT (§8.2.3). `expectedRows` is the input
// batch size; the output batch axis must match it.
std::vector<Prediction> readOutputs(const schema::OutputBinding& output, const core::Tensor& tensor,
                                    std::size_t expectedRows);

}  // namespace nitro::onnx::tabular::engine
