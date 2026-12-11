#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "morph/ParadigmTable.hpp"

namespace nitro::onnx::text::morph {

// One UD feature as `Name=Value`, sorted by name, with an empty value kept: the
// difference between "the feature does not apply" and "it applies with no value"
// must survive to the caller, so absence is expressed by the pair not existing.
using UdFeatureSet = std::vector<std::pair<std::string, std::string>>;

// Canonical UD value: first letter upper, rest lower, multi-values split on ','
// and re-joined in byte order ("Nom,Acc"). ASCII only, because UD values are.
// Locale-independent by construction: no std::toupper, no system locale.
std::string canonicalFeatureValue(std::string_view value);

// What a feature set asks generate() to produce.
struct SlotRequest {
  MorphPos pos = MorphPos::Noun;
  MorphSlot slot = MorphSlot::Plural;
  // "Give me the citation form." English has no base-form row in the table, so
  // this is answered by echoing the lemma and never routed to a slot: routing it
  // would need a fake slot and would collide with invariants like "sheep".
  bool identity = false;
};

// The slot a feature set names, or nullopt when the combination names no English
// slot. Matching is on the whole set, not per feature: `Number=Plur` alone is a
// noun plural, while `Number=Plur` with `Tense=Pres` is not a request English can
// answer, and picking the "closest" slot would return a form nobody asked for.
std::optional<SlotRequest> requestForFeatures(const UdFeatureSet& features);

// True for the 18 names the spec's `UdFeatures` struct carries. Used to reject
// unknown keys instead of silently dropping them.
bool isUdFeatureName(std::string_view name);

}  // namespace nitro::onnx::text::morph