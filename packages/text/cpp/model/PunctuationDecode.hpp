#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "EnginePostProcess.hpp"
#include "ModelContract.hpp"
#include "TokenDecoding.hpp"
#include "base/utf8_offset.hpp"

namespace nitro::onnx::text {

// Aggregates one text's raw punctuation subword logits per real word, remaps the
// raw winner through `labelMap` onto the frozen contract labels, and skips
// special, incomplete and pure-punctuation/whitespace tokens. Pure: no session,
// adapter or Nitro involvement, so the rules can be unit-tested directly.
//
// `labelMap` has one entry per raw class: labelMap[raw] is the contract label id.
// A returned word's `labelId` is the contract id (0 = none), `label` the matching
// contract label string.
std::vector<WordPrediction> aggregatePunctRow(
    const float* logits, size_t sequence, size_t classes,
    const std::vector<std::int32_t>& wordIds, const std::vector<Utf16Span>& offsets,
    const std::vector<std::uint8_t>* specialMask, const std::vector<std::int32_t>& incompleteIds,
    const std::string& text, Activation activation, NerAggregation aggregation,
    const std::vector<std::string>& id2label, const std::vector<std::int32_t>& labelMap);

}  // namespace nitro::onnx::text
