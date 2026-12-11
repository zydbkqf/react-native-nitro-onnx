#pragma once

#include <optional>
#include <string>

#include "JiebaDictionary.hpp"

namespace nitro::onnx::text {

struct JiebaLoadPaths {
  std::string dict;
  std::string hmm;
  std::string userDict;  // empty when the caller supplied none
};

// Concrete paths for one segmenter: the caller's config when it gave one, the
// packaged `dict-jieba` unit when it did not.
//
// This lives in one place because three components need the same answer. Three
// copies of the fallback would be three chances to disagree about which
// dictionary backs "the default Chinese split", and that disagreement shows up as
// different word boundaries for the same sentence depending on which API was
// called - the kind of bug nobody reports as a bug.
//
// An explicit config always wins, even when a bundle is present: an app that
// ships its own dictionary must not be second-guessed by a newer package.
JiebaLoadPaths resolveJiebaPaths(const std::optional<::margelo::nitro::onnx::text::JiebaDictionary>& config,
                                 const char* component);

}  // namespace nitro::onnx::text