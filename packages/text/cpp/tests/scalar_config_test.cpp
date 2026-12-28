// Scalar config cast guards (High H2): configuration scalars arrive as doubles.
// The guards reject NaN, infinity, fractions, negatives and overflow before the
// bounded integer cast, so a degenerate number cannot truncate past an upper
// bound that is only checked after the cast.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/scalar_config_test

#include <cmath>
#include <cstdio>
#include <limits>
#include <string>

#include "TextErrors.hpp"
#include "model/ScalarConfig.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
  }
}

// True when requireCount throws with the expected code.
bool rejectsCount(double value, bool positive, TextErrorCode code) {
  try {
    (void)requireCount(value, "count", positive, code);
  } catch (const TextException& error) {
    return error.code() == code;
  }
  return false;
}

bool rejectsTokenId(double value, TextErrorCode code) {
  try {
    (void)requireNonNegTokenId(value, "tokenId", code);
  } catch (const TextException& error) {
    return error.code() == code;
  }
  return false;
}

void positiveCountAcceptsIntegers() {
  check(requireCount(1.0, "count", true, TextErrorCode::ConfigInvalid) == 1, "count 1 survives");
  check(requireCount(100.0, "count", true, TextErrorCode::ConfigInvalid) == 100, "count 100 survives");
}

void positiveCountRejectsDegenerates() {
  check(rejectsCount(std::nan(""), true, TextErrorCode::ConfigInvalid), "NaN count rejected");
  check(rejectsCount(std::numeric_limits<double>::infinity(), true, TextErrorCode::ConfigInvalid),
        "+Inf count rejected");
  check(rejectsCount(-std::numeric_limits<double>::infinity(), true, TextErrorCode::ConfigInvalid),
        "-Inf count rejected");
  check(rejectsCount(0.0, true, TextErrorCode::ConfigInvalid), "0 rejected by positive count");
  check(rejectsCount(-1.0, true, TextErrorCode::ConfigInvalid), "negative count rejected");
  check(rejectsCount(1.5, true, TextErrorCode::ConfigInvalid), "fractional count rejected");
  check(rejectsCount(1e20, true, TextErrorCode::ConfigInvalid), "count above size_t max rejected");
  check(rejectsCount(1e300, true, TextErrorCode::ConfigInvalid), "count overflow rejected");
}

void nonNegativeCountAcceptsZero() {
  check(requireCount(0.0, "count", false, TextErrorCode::ConfigInvalid) == 0, "0 allowed when non-negative");
  check(requireCount(5.0, "count", false, TextErrorCode::ConfigInvalid) == 5, "5 survives");
  check(rejectsCount(-1.0, false, TextErrorCode::ConfigInvalid), "negative rejected by non-negative count");
  check(rejectsCount(2.5, false, TextErrorCode::ConfigInvalid), "fraction rejected by non-negative count");
}

void tokenIdBounds() {
  check(requireNonNegTokenId(0.0, "tokenId", TextErrorCode::InvalidInput) == 0, "id 0 survives");
  check(requireNonNegTokenId(2147483647.0, "tokenId", TextErrorCode::InvalidInput) == 2147483647,
        "int32 max survives");
  check(rejectsTokenId(-1.0, TextErrorCode::InvalidInput), "negative id rejected");
  check(rejectsTokenId(2147483648.0, TextErrorCode::InvalidInput), "above int32 max rejected");
  check(rejectsTokenId(1.5, TextErrorCode::InvalidInput), "fractional id rejected");
  check(rejectsTokenId(std::nan(""), TextErrorCode::InvalidInput), "NaN id rejected");
  check(rejectsTokenId(std::numeric_limits<double>::infinity(), TextErrorCode::InvalidInput),
        "+Inf id rejected");
}

void errorCodeSurvives() {
  // Load-time scalars report CONFIG_INVALID; per-run options report INVALID_INPUT.
  check(rejectsCount(-3.0, true, TextErrorCode::ConfigInvalid), "load rejection keeps CONFIG_INVALID");
  check(rejectsCount(-3.0, true, TextErrorCode::InvalidInput), "run rejection keeps INVALID_INPUT");
}

}  // namespace

int main() {
  positiveCountAcceptsIntegers();
  positiveCountRejectsDegenerates();
  nonNegativeCountAcceptsZero();
  tokenIdBounds();
  errorCodeSurvives();
  if (g_failures == 0) {
    std::printf("scalar_config_test: ok\n");
    return 0;
  }
  std::fprintf(stderr, "scalar_config_test: %d failure(s)\n", g_failures);
  return 1;
}
