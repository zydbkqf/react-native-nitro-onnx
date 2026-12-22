#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace nitro::onnx::tabular {

// SHA-256 (FIPS 180-4) as lowercase hex.
//
// Two contracts depend on it: the model artifact identity in a result envelope
// (`modelArtifactDigest`) and the asset checksums in the manifest. Both need one
// shared implementation so the bytes hashed at load time and the bytes recorded
// in the manifest produce the same string.
std::string sha256Hex(std::string_view bytes);

// Incremental form, for callers that must not hold a whole file in memory.
// The resolver hashes multi-megabyte dictionaries today and will hash model
// weights later; reading a 300MB file into a std::string just to compute a
// digest is a peak-memory bug waiting for a bigger asset.
class Sha256 {
 public:
  Sha256();

  // Throws std::overflow_error once the total would pass the 2^64-1 *bit* limit
  // SHA-256 is defined for. No real dictionary comes close, but a hasher used as
  // a building block should not silently wrap its length counter: the digest it
  // would then produce is a valid-looking hash of a message nobody hashed.
  void update(std::string_view bytes);
  // Finalises and returns lowercase hex. The object is spent afterwards: a
  // second call would hash the padding twice, so it returns the same result
  // rather than pretending to continue.
  std::string hexDigest();

 private:
  std::array<std::uint32_t, 8> state_;
  std::array<unsigned char, 64> buffer_{};
  std::size_t buffered_ = 0;
  std::uint64_t totalBytes_ = 0;
  bool finalised_ = false;
  std::string digest_;
};

}  // namespace nitro::onnx::tabular