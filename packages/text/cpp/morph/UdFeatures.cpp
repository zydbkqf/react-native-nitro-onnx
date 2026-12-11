#include "morph/UdFeatures.hpp"

#include <algorithm>
#include <set>

namespace nitro::onnx::text::morph {
namespace {

constexpr std::string_view kFeatureNames[] = {
    "Animacy", "Aspect",   "Case",    "Definite", "Degree",   "Gender",
    "Mood",    "Number",   "NumType", "Person",   "Polarity", "Poss",
    "PronType", "Reflex",  "Tense",   "Variant",  "VerbForm", "Voice",
};

std::string_view trim(std::string_view text) {
  while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) text.remove_prefix(1);
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.remove_suffix(1);
  return text;
}

}  // namespace

std::string canonicalFeatureValue(std::string_view value) {
  std::string out;
  out.reserve(value.size());
  std::vector<std::string> parts;
  std::string current;
  for (const char ch : value) {
    if (ch == ',') {
      parts.push_back(std::move(current));
      current.clear();
      continue;
    }
    current.push_back(ch);
  }
  parts.push_back(std::move(current));

  std::vector<std::string> canonical;
  canonical.reserve(parts.size());
  for (std::string part : parts) {
    const std::string_view trimmed = trim(part);
    std::string normalised;
    normalised.reserve(trimmed.size());
    for (const char ch : trimmed) {
      // ASCII only: UD values are `Past`/`Nom`/`3`, and a non-ASCII value is a
      // caller mistake that must not be silently rewritten.
      normalised.push_back(ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch);
    }
    if (!normalised.empty() && normalised.front() >= 'a' && normalised.front() <= 'z') {
      normalised.front() = static_cast<char>(normalised.front() - 'a' + 'A');
    }
    canonical.push_back(std::move(normalised));
  }
  // Byte order, so `Nom,Acc` and `Acc,Nom` cannot become two different keys.
  std::sort(canonical.begin(), canonical.end());
  canonical.erase(std::unique(canonical.begin(), canonical.end()), canonical.end());
  for (const std::string& part : canonical) {
    if (!out.empty()) out.push_back(',');
    out.append(part);
  }
  return out;
}

std::optional<SlotRequest> requestForFeatures(const UdFeatureSet& features) {
  std::set<std::string> named;
  for (const auto& [name, value] : features) named.insert(name + "=" + value);

  // Whole-set matching: a request with an extra feature is a different request,
  // and answering it with the subset's slot would silently ignore what was asked.
  const auto matches = [&named](std::initializer_list<const char*> expected) {
    if (named.size() != expected.size()) return false;
    for (const char* candidate : expected) {
      if (named.find(candidate) == named.end()) return false;
    }
    return true;
  };

  if (named.empty()) return std::nullopt;

  SlotRequest request;
  if (matches({"VerbForm=Ger"})) {
    request.pos = MorphPos::Verb;
    request.slot = MorphSlot::PresPart;
    return request;
  }
  if (matches({"Tense=Past", "VerbForm=Part"})) {
    request.pos = MorphPos::Verb;
    request.slot = MorphSlot::PastPart;
    return request;
  }
  if (matches({"Tense=Past", "VerbForm=Fin"})) {
    request.pos = MorphPos::Verb;
    request.slot = MorphSlot::Past;
    return request;
  }
  if (matches({"Number=Sing", "Person=3", "Tense=Pres", "VerbForm=Fin"})) {
    request.pos = MorphPos::Verb;
    request.slot = MorphSlot::ThirdSg;
    return request;
  }
  if (matches({"VerbForm=Inf"})) {
    request.pos = MorphPos::Verb;
    request.identity = true;
    return request;
  }
  if (matches({"Number=Plur"})) {
    request.pos = MorphPos::Noun;
    request.slot = MorphSlot::Plural;
    return request;
  }
  if (matches({"Degree=Cmp"})) {
    request.pos = MorphPos::Adjective;
    request.slot = MorphSlot::Cmp;
    return request;
  }
  if (matches({"Degree=Sup"})) {
    request.pos = MorphPos::Adjective;
    request.slot = MorphSlot::Sup;
    return request;
  }
  return std::nullopt;
}

bool isUdFeatureName(std::string_view name) {
  return std::any_of(std::begin(kFeatureNames), std::end(kFeatureNames),
                     [name](std::string_view candidate) { return candidate == name; });
}

}  // namespace nitro::onnx::text::morph