#pragma once

#include <string>
#include <string_view>

#include "NgramTypes.hpp"

namespace nitro::onnx::text {

/**
 * Parses NGM1 v1 (§5.9) without touching the filesystem. Structural violations
 * (bad magic, unaligned offset, non-zero gap, trailing bytes, cross references)
 * are `ModelLoadFailed`. Contract checks against the caller's declaration are
 * separate so a valid file used the wrong way stays `ContractMismatch`.
 */
NgramStatus parseNgram1(std::string_view bytes, NgramModel& out, std::string* error);

/** Checks the declared tokenization string and fingerprint against metadata. */
NgramStatus validateNgramContract(const NgramModel& model, const std::string& declaredTokenization,
                                  const std::string& fingerprint, std::string* error);

/** Serialises a model with canonical layout; used by tests and converters. */
NgramStatus writeNgram1(const NgramModel& model, std::string& out, std::string* error);

}
