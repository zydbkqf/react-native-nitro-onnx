#pragma once

#include <string>
#include <string_view>

#include "dependency/DependencyTypes.hpp"

namespace nitro::onnx::text {

enum class DependencyLabelStatus {
  Ok,
  InvalidJson,
  MissingRelVocab,
  MissingPosVocab,
  /** Two keys mapped to the same id. */
  DuplicateId,
  /** Ids have a hole, so `id -> label` indexing would read the wrong entry. */
  NonDenseIds,
};

/**
 * Reads the flat `rel_vocab` / `pos_vocab` objects out of the parser's
 * `vocabs.json` (§5.4). Only the subset the runtime needs is parsed: the file is
 * produced by the training repository and carries unrelated keys as well.
 */
DependencyLabelStatus parseDependencyLabels(std::string_view json, DependencyLabelSet& out);

}
