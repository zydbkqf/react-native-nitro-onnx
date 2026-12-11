#pragma once

#include <string>
#include <string_view>

namespace nitro::onnx::text {

// SHA-256 (FIPS 180-4) as lowercase hex.
//
// Two contracts depend on it: the model artifact identity in a result envelope
// (`modelArtifactDigest`) and, later, the asset checksums in the manifest. Both
// need one shared implementation so the bytes hashed at load time and the bytes
// recorded in the manifest produce the same string.
std::string sha256Hex(std::string_view bytes);

}  // namespace nitro::onnx::text