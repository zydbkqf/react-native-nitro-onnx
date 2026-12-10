// Numeric checks for the model half of §6.5: activations, pooling, normalisation
// and cosine. These run without ONNX Runtime because the engine code is pure.
//
// Build:  cmake -S packages/text -B /tmp/text-build -DNITRO_ONNX_TEXT_BUILD_TESTS=ON
// Run:    /tmp/text-build/pooling_engine_test

#include <cmath>
#include <cstdio>
#include <vector>

#include "model/PoolingEngine.hpp"

using namespace nitro::onnx::text;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    ++g_failures;
  }
}

bool near(float a, float b, float eps = 1e-5f) {
  return std::fabs(a - b) <= eps;
}

void testSoftmax() {
  const std::vector<float> logits{1.0f, 2.0f, 3.0f};
  const auto probs = activate(logits.data(), logits.size(), Activation::Softmax);
  const float total = probs[0] + probs[1] + probs[2];
  check(near(total, 1.0f, 1e-4f), "softmax sums to 1");
  check(probs[2] > probs[1] && probs[1] > probs[0], "softmax keeps the order");

  // Large logits must not overflow: the max-subtraction is the only reason this passes.
  const std::vector<float> hot{1e30f, -1e30f};
  const auto hotProbs = activate(hot.data(), hot.size(), Activation::Softmax);
  check(near(hotProbs[0], 1.0f, 1e-4f) && near(hotProbs[1], 0.0f, 1e-4f), "softmax survives extreme logits");
}

void testSigmoidAndNone() {
  const std::vector<float> logits{0.0f, 2.0f, -2.0f};
  const auto sig = activate(logits.data(), logits.size(), Activation::Sigmoid);
  check(near(sig[0], 0.5f), "sigmoid(0) is 0.5");
  check(near(sig[1], 0.8807971f, 1e-4f), "sigmoid(2)");
  check(near(sig[2], 0.1192029f, 1e-4f), "sigmoid(-2)");

  const auto same = activate(logits.data(), logits.size(), Activation::None);
  check(same == logits, "none is an identity");
}

void testPooling() {
  // Two rows, three positions, two dimensions; the mask hides the last position
  // of the second row, so mean must divide by 2 there and max must ignore it.
  const std::vector<float> hidden{
      1, 2, 3, 4, 5, 6,      // row 0: [1,2] [3,4] [5,6]
      7, 8, 9, 10, 11, 12,   // row 1: [7,8] [9,10] [11,12]
  };
  const std::vector<unsigned char> mask{1, 1, 1, 1, 1, 0};

  const auto mean = poolSequences(hidden.data(), 2, 3, 2, mask.data(), Pooling::Mean);
  check(mean.size() == 4, "mean shape");
  check(near(mean[0], 3.0f) && near(mean[1], 4.0f), "mean row 0");
  check(near(mean[2], 8.0f) && near(mean[3], 9.0f), "mean row 1 excludes the pad");

  const auto max = poolSequences(hidden.data(), 2, 3, 2, mask.data(), Pooling::Max);
  check(near(max[0], 5.0f) && near(max[1], 6.0f), "max row 0");
  check(near(max[2], 9.0f) && near(max[3], 10.0f), "max row 1 excludes the pad");

  const auto cls = poolSequences(hidden.data(), 2, 3, 2, mask.data(), Pooling::Cls);
  check(near(cls[0], 1.0f) && near(cls[1], 2.0f), "cls row 0");
  check(near(cls[2], 7.0f) && near(cls[3], 8.0f), "cls row 1");

  // A fully masked row has nothing to average; zeros beat NaN.
  const std::vector<unsigned char> empty{1, 1, 1, 0, 0, 0};
  const auto zeroed = poolSequences(hidden.data(), 2, 3, 2, empty.data(), Pooling::Mean);
  check(near(zeroed[2], 0.0f) && near(zeroed[3], 0.0f), "fully masked row yields zeros");
}

void testNormalizeAndCosine() {
  std::vector<float> v{3.0f, 4.0f};
  normalizeL2(v.data(), v.size());
  check(near(v[0], 0.6f) && near(v[1], 0.8f), "normalizeL2");

  const std::vector<float> zero{0.0f, 0.0f};
  std::vector<float> z = zero;
  normalizeL2(z.data(), z.size());
  check(z == zero, "zero vector stays zero");

  check(near(cosineSimilarity(v.data(), v.data(), 2), 1.0f), "cosine of equal vectors");
  const std::vector<float> opposite{-0.6f, -0.8f};
  check(near(cosineSimilarity(v.data(), opposite.data(), 2), -1.0f), "cosine of opposite vectors");
  check(near(cosineSimilarity(v.data(), zero.data(), 2), 0.0f), "cosine against zero is 0");
}

}  // namespace

int main() {
  testSoftmax();
  testSigmoidAndNone();
  testPooling();
  testNormalizeAndCosine();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", g_failures);
    return 1;
  }
  std::printf("pooling_engine_test ok\n");
  return 0;
}
