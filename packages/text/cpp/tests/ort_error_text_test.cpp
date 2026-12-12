// The one runtime message this package rewrites. What matters is the boundary:
// the phrase is recognised wherever the runtime puts it and in any casing, but a
// failure for another reason keeps the runtime's own wording instead of being
// relabelled as an external-data problem.

#include <cstdio>
#include <string>

#include "base/ort_error_text.hpp"

using nitro::onnx::text::mentionsExternalData;

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& what) {
  ++checks;
  if (!condition) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++failures;
  }
}

}  // namespace

int main() {
  // The sentence measured on ORT 1.32 when a model with external initializers is
  // parsed from bytes.
  check(mentionsExternalData(
            "External data path validation failed for initializer: encoder.block.0.weight "
            "Error: External data path for model loaded from bytes escapes working directory."),
        "the runtime's own sentence is recognised");

  check(mentionsExternalData("external data"), "the phrase alone is enough");
  check(mentionsExternalData("FAIL : EXTERNAL DATA is missing"), "uppercase is recognised");
  check(mentionsExternalData("prefix External Data suffix"), "mixed case in the middle is recognised");

  // Boundaries: near misses are not this failure, and relabelling them would
  // hide what actually went wrong.
  check(!mentionsExternalData(""), "an empty message is not this failure");
  check(!mentionsExternalData("external"), "a prefix of the phrase is not enough");
  check(!mentionsExternalData("data is external"), "the words in the other order are not enough");
  check(!mentionsExternalData("protobuf parsing failed"), "another load failure is left alone");

  if (failures == 0) {
    std::printf("%d checks, 0 failures\n", checks);
    return 0;
  }
  std::fprintf(stderr, "%d checks, %d failures\n", checks, failures);
  return 1;
}