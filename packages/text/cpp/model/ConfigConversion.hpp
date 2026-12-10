#pragma once

#include "ModelContract.hpp"

#include "TextModelConfig.hpp"

namespace nitro::onnx::text {

// Turns the nitrogen-generated config (flat, numbers as doubles) into the plain
// struct the engines consume. Everything that a C++ caller cannot express — a
// non-integer batch size, a fractional sequence cap — is rejected here so the
// engines never see a truncated number.
ModelConfig modelConfigFromSpec(const ::margelo::nitro::onnx::text::TextModelConfig& spec);

}  // namespace nitro::onnx::text
