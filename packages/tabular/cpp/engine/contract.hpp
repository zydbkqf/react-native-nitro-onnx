#pragma once

#include <string>
#include <vector>

#include "nitro_onnx/core/metadata.hpp"
#include "schema/tabular_schema.hpp"

namespace nitro::onnx::tabular::engine {

// The agreement between the parsed schema and the loaded model's metadata,
// made once at load (§8.1, §8.2, §12.1). Every run uses this and never re-reads
// the schema for shape/dtype decisions.
struct ResolvedContract {
  // Every declared input has a dynamic batch axis (§8.1.3). M1 has no per-row
  // static-batch scheduler, so any static extent is rejected at load; `fixedBatch`
  // is retained for the M2 static/per-row path.
  bool dynamicBatch = true;
  size_t fixedBatch = 0;
  // Schema-declared input names in binding order, each confirmed present in
  // metadata.
  std::vector<std::string> inputNames;
  std::string outputName;
};

// Cross-checks schema bindings against model metadata. Throws
// MODEL_CONTRACT_MISMATCH on a name/rank/dtype/shape/element-count mismatch,
// STATIC_BATCH_UNSUPPORTED on a static batch > 1, and DTYPE_CAST_REJECTED when a
// declared dtype is not the M1-supported float32.
ResolvedContract resolveContract(const schema::TabularSchema& schema,
                                 const ::nitro_onnx::core::ModelMetadata& metadata);

}  // namespace nitro::onnx::tabular::engine
