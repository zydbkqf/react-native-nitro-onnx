#pragma once

#include <string>
#include <unordered_map>

#include "assets/json.hpp"
#include "engine/cell.hpp"
#include "TabularErrors.hpp"

namespace nitro::onnx::tabular::engine {

// Category vocabulary loaded from a package asset (design §5.1, §9.1). The
// package file is `{"values": ["region_a", "region_b"]}`: the array index is the
// category id (0..n-1). `unknownId` and `missingId` are configured on the
// schema feature and are kept distinct from the vocabulary ids.
class VocabLookup {
 public:
  VocabLookup() = default;

  // Builds the map from a parsed `{"values": [...]}` object. A duplicate value
  // throws ConfigInvalid; an empty vocabulary is legal (every cell resolves to
  // the unknown/missing id).
  static VocabLookup parse(const assets::JsonValue& root);

  // Resolves one boundary cell to a category id. A null / empty / whitespace
  // string routes to `missingId`; a known string routes to its index; an
  // unknown string routes to `unknownId`. A boolean or number is a type
  // mismatch (never coerced).
  int lookup(const CellValue& cell, int unknownId, int missingId, ErrorContext context = {}) const;

  std::size_t size() const { return index_.size(); }

  // Current number of hash buckets (measured fact, not an allocation size).
  std::size_t bucketCount() const { return index_.bucket_count(); }

  // Total UTF-8 key bytes across all entries (measured fact, excludes the SSO /
  // heap block overhead and string object itself).
  std::size_t keyBytes() const {
    std::size_t total = 0;
    for (const auto& [key, value] : index_) {
      total += key.size();
    }
    return total;
  }

 private:
  std::unordered_map<std::string, int> index_;
};

}  // namespace nitro::onnx::tabular::engine
