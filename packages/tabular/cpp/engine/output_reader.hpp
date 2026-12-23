#pragma once

#include <cstddef>
#include <vector>

#include "schema/tabular_schema.hpp"
#include "engine/binder.hpp"

namespace nitro::onnx::tabular::engine {

// Pure output-binding reader with no core::Tensor / ORT dependency. `data`
// points to a row-major [rows, classes] float32 buffer; `shape` is its [N, C]
// shape. Throws TabularException(ModelContractMismatch / OutOfRangeOutput) on a
// shape, dtype-adjacent layout, or element-level violation.
//
// The binder wrapper reads the Tensor's dtype/shape/data and delegates here so
// the element rules can be exercised by the host pure-logic tests without
// linking ONNX Runtime.
std::vector<Prediction> readOutputsBinding(const schema::OutputBinding& output,
                                           const float* data,
                                           const std::vector<int64_t>& shape,
                                           std::size_t expectedRows);

}  // namespace nitro::onnx::tabular::engine
