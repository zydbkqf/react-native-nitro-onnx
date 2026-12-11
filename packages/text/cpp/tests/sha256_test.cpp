// SHA-256 against the FIPS 180-4 vectors (FIPS 180-4 Appendix B plus the
// published one-million-'a' case). The digests are also what
// `modelArtifactDigest` publishes, so a silent change here would invalidate
// every recorded provenance value.

#include <cstdio>
#include <string>
#include <string_view>

#include "base/sha256.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void checkDigest(const std::string& input, const char* expected, const char* what) {
  const std::string actual = sha256Hex(input);
  if (actual != expected) {
    std::fprintf(stderr, "FAIL: %s\n  got      %s\n  expected %s\n", what, actual.c_str(), expected);
    ++g_failures;
  }
}

}  // namespace

int main() {
  checkDigest("", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "empty");
  checkDigest("abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "abc");
  checkDigest("The quick brown fox jumps over the lazy dog",
              "d7a8fbb307d7809469ca9abcb0082e4f8d5651e46d3cdb762d02d0bf37c9e592", "pangram");
  // 56 bytes: the length field does not fit in the first block, so this is the
  // only case that exercises the two-block tail.
  checkDigest("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "two-block tail");
  checkDigest(std::string(64, 'a'), "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
              "one full block");
  checkDigest(std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0",
              "millon a");

  // The incremental form has to agree with the one-shot form at every split,
  // including the boundaries where the block buffer wraps (63/64/65) and where
  // the tail becomes two blocks (55/56).
  {
    const std::string payload = std::string(300, 'a') + "tail";
    const std::string expected = sha256Hex(payload);
    for (const std::size_t split : {std::size_t(0), std::size_t(1), std::size_t(55), std::size_t(56),
                                    std::size_t(63), std::size_t(64), std::size_t(65), payload.size()}) {
      Sha256 hasher;
      hasher.update(std::string_view(payload).substr(0, split));
      hasher.update(std::string_view(payload).substr(split));
      if (hasher.hexDigest() != expected) {
        std::fprintf(stderr, "FAIL: incremental sha256 differs at split %zu\n", split);
        ++g_failures;
      }
    }
    // Many small updates: the block buffer must accumulate across calls.
    Sha256 bytewise;
    for (const char c : payload) bytewise.update(std::string_view(&c, 1));
    if (bytewise.hexDigest() != expected) {
      std::fprintf(stderr, "FAIL: byte-wise incremental sha256 differs\n");
      ++g_failures;
    }
    // Finalising twice returns the first result instead of hashing the padding again.
    if (bytewise.hexDigest() != expected) {
      std::fprintf(stderr, "FAIL: second hexDigest() changed the result\n");
      ++g_failures;
    }
  }

  if (g_failures == 0) {
    std::printf("sha256_test: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "sha256_test: %d failure(s)\n", g_failures);
  return 1;
}