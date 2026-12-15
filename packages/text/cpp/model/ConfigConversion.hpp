#pragma once

#include "ModelContract.hpp"

#include "TextModelConfig.hpp"

namespace nitro::onnx::text {

// Turns the nitrogen-generated config (flat, numbers as doubles) into the plain
// struct the engines consume. Everything that a C++ caller cannot express — a
// non-integer batch size, a fractional sequence cap — is rejected here so the
// engines never see a truncated number.
ModelConfig modelConfigFromSpec(const ::margelo::nitro::onnx::text::TextModelConfig& spec);

// Shared EP-preference mapping for the other load configs (punctuator, parser,
// rewrite). The list wins: the `provider` shorthand fills in only when no list
// was supplied or the list is explicitly empty. A supplied list whose entries
// the text guard strips still wins, leaving the session on CPU rather than
// falling through to the shorthand. Mirrors the precedence in modelConfigFromSpec.
std::vector<::nitro_onnx::core::EpPreference> epPreferencesFromSpec(
    const std::optional<std::vector<::margelo::nitro::onnx::text::EpPreference>>& list,
    const std::optional<std::string>& provider);

}  // namespace nitro::onnx::text
