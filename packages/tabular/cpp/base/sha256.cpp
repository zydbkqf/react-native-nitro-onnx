#include "base/sha256.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

namespace nitro::onnx::tabular {
namespace {

constexpr uint32_t kRound[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u,
    0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu,
    0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu,
    0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
    0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u,
    0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u,
    0xc67178f2u};

constexpr uint32_t initialState[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};

inline uint32_t rotateRight(uint32_t value, uint32_t bits) {
  return (value >> bits) | (value << (32 - bits));
}

uint32_t loadBigEndian(const unsigned char* bytes) {
  return (static_cast<uint32_t>(bytes[0]) << 24) | (static_cast<uint32_t>(bytes[1]) << 16) |
         (static_cast<uint32_t>(bytes[2]) << 8) | static_cast<uint32_t>(bytes[3]);
}

void compress(uint32_t state[8], const unsigned char* block) {
  uint32_t schedule[64];
  for (size_t i = 0; i < 16; i++) {
    schedule[i] = loadBigEndian(block + i * 4);
  }
  for (size_t i = 16; i < 64; i++) {
    const uint32_t s0 = rotateRight(schedule[i - 15], 7) ^ rotateRight(schedule[i - 15], 18) ^
                        (schedule[i - 15] >> 3);
    const uint32_t s1 = rotateRight(schedule[i - 2], 17) ^ rotateRight(schedule[i - 2], 19) ^
                        (schedule[i - 2] >> 10);
    schedule[i] = schedule[i - 16] + s0 + schedule[i - 7] + s1;
  }

  uint32_t a = state[0];
  uint32_t b = state[1];
  uint32_t c = state[2];
  uint32_t d = state[3];
  uint32_t e = state[4];
  uint32_t f = state[5];
  uint32_t g = state[6];
  uint32_t h = state[7];

  for (size_t i = 0; i < 64; i++) {
    const uint32_t s1 = rotateRight(e, 6) ^ rotateRight(e, 11) ^ rotateRight(e, 25);
    const uint32_t choice = (e & f) ^ (~e & g);
    const uint32_t temp1 = h + s1 + choice + kRound[i] + schedule[i];
    const uint32_t s0 = rotateRight(a, 2) ^ rotateRight(a, 13) ^ rotateRight(a, 22);
    const uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temp2 = s0 + majority;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

void appendHex(std::string& out, uint32_t value) {
  static constexpr char kDigits[] = "0123456789abcdef";
  for (int shift = 28; shift >= 0; shift -= 4) {
    out.push_back(kDigits[(value >> shift) & 0xFu]);
  }
}

}  // namespace

Sha256::Sha256() {
  for (size_t i = 0; i < 8; i++) state_[i] = initialState[i];
}

void Sha256::update(std::string_view bytes) {
  if (finalised_) return;

  // Checked addition, then the spec's own bound. The length field is 64 bits of
  // *bits*, so the message must stay under 2^64 bits; past that the digest would
  // describe something SHA-256 never accepts.
  constexpr std::uint64_t kMaxLength = std::numeric_limits<std::uint64_t>::max();
  if (bytes.size() > kMaxLength - totalBytes_) {
    throw std::overflow_error("Sha256: total length would overflow 2^64-1 bytes");
  }
  totalBytes_ += static_cast<std::uint64_t>(bytes.size());
  if (totalBytes_ > kMaxLength / 8) {
    throw std::overflow_error("Sha256: total length exceeds the 2^64-1 bit limit");
  }

  const auto* data = reinterpret_cast<const unsigned char*>(bytes.data());

  size_t index = 0;
  if (buffered_ != 0) {
    // Fill the partial block first, so every later block starts aligned.
    while (buffered_ < 64 && index < bytes.size()) buffer_[buffered_++] = data[index++];
    if (buffered_ == 64) {
      compress(state_.data(), buffer_.data());
      buffered_ = 0;
    }
  }
  while (index + 64 <= bytes.size()) {
    compress(state_.data(), data + index);
    index += 64;
  }
  while (index < bytes.size()) buffer_[buffered_++] = data[index++];
}

std::string Sha256::hexDigest() {
  if (finalised_) return digest_;
  finalised_ = true;

  // Tail: remaining bytes, 0x80, zero padding, then the 64-bit big-endian bit
  // length. Always between one and two blocks, so one buffer covers both.
  std::array<unsigned char, 128> tail{};
  for (size_t i = 0; i < buffered_; i++) tail[i] = buffer_[i];
  tail[buffered_] = 0x80;
  const size_t tailBytes = buffered_ + 1 + 8 <= 64 ? 64 : 128;
  const uint64_t bitLength = totalBytes_ * 8;
  for (size_t i = 0; i < 8; i++) {
    tail[tailBytes - 1 - i] = static_cast<unsigned char>((bitLength >> (8 * i)) & 0xFFu);
  }
  compress(state_.data(), tail.data());
  if (tailBytes == 128) {
    compress(state_.data(), tail.data() + 64);
  }

  std::string out;
  out.reserve(64);
  for (const uint32_t word : state_) appendHex(out, word);
  digest_ = std::move(out);
  return digest_;
}

std::string sha256Hex(std::string_view bytes) {
  Sha256 hasher;
  hasher.update(bytes);
  return hasher.hexDigest();
}

}  // namespace nitro::onnx::tabular
