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
  // Every declared input shares the same batch axis. A dynamic axis (-1) sets
  // `dynamicBatch`; a fixed extent K (1 <= K <= kMaxStaticBatch) sets
  // `dynamicBatch=false` and `fixedBatch=K`, and the engine runs the batch in
  // K-row chunks. Extents above kMaxStaticBatch are rejected at load.
  bool dynamicBatch = true;
  size_t fixedBatch = 0;
  // Schema-declared input names in binding order, each confirmed present in
  // metadata.
  std::vector<std::string> inputNames;
  std::string outputName;
};

// Largest static batch a loaded model may declare. A static extent is meant for
// export-time fixed shapes; anything larger than this is a modelling mistake and
// is rejected at load rather than chunked thousands of times at run time.
constexpr std::size_t kMaxStaticBatch = 64;

// Cross-checks schema bindings against model metadata. Throws
// MODEL_CONTRACT_MISMATCH on a name/rank/dtype/shape/element-count mismatch,
// STATIC_BATCH_UNSUPPORTED on a static batch extent outside [1, kMaxStaticBatch], and
// DTYPE_CAST_REJECTED when a declared dtype is not the M1-supported float32.
ResolvedContract resolveContract(const schema::TabularSchema& schema,
                                 const ::nitro_onnx::core::ModelMetadata& metadata);

}  // namespace nitro::onnx::tabular::engine
