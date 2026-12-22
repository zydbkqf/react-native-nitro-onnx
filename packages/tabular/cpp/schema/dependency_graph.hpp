#pragma once

#include <string>
#include <vector>

#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::schema {

// Validates the continuous-feature dependency DAG (design §5.10) and returns the
// topological execution order as feature names. Kahn's algorithm orders the
// nodes; where several legal orders exist, the original declaration order is
// the stable tie-breaker. Throws:
//   - CONFIG_INVALID on a dangling / self / duplicate dependency or a duplicated
//     feature name;
//   - FEATURE_DEPENDENCY_CYCLE when a cycle exists, with the cycle path in the
//     message;
//   - FEATURE_DEPENDENCY_UNSUPPORTED on a disallowed dependency shape (e.g. a
//     continuous feature referencing a categorical node).
std::vector<std::string> topologicalOrder(const TabularSchema& schema);

}  // namespace nitro::onnx::tabular::schema
