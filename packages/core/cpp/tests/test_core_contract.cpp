#include "nitro_onnx/core/native_api_version.hpp"
#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/version_check.hpp"
#include "nitro_onnx/core/tensor_view.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <variant>
#include <vector>

using namespace nitro_onnx::core;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

TensorView viewOf(const void* data, std::size_t bytes, std::vector<std::int64_t> shape,
                  DType dtype) {
  TensorView view;
  view.data = data;
  view.bytes = bytes;
  view.shape = std::move(shape);
  view.dtype = dtype;
  return view;
}

std::string whyOf(const TensorView& view) {
  std::string why;
  if (view.validate(why)) {
    return "ok";
  }
  return why;
}

void testValidViews() {
  float scalar = 1.0f;
  check(whyOf(viewOf(&scalar, 4, {}, DType::Float32)) == "ok", "scalar float32");

  std::vector<float> nchw(1 * 3 * 4 * 5);
  check(whyOf(viewOf(nchw.data(), nchw.size() * sizeof(float), {1, 3, 4, 5},
                     DType::Float32)) == "ok",
        "dense NCHW");

  // A zero dimension is a legal empty tensor, and null data is legal exactly
  // when nothing would be read.
  check(whyOf(viewOf(nullptr, 0, {0, 3}, DType::Float32)) == "ok", "empty with null data");
}

void testByteMismatch() {
  std::vector<std::int64_t> shape{1, 3, 4};
  float data[16] = {};
  const std::string why = whyOf(viewOf(data, 192, shape, DType::Float32));
  check(why != "ok", "192 bytes for shape [1,3,4] is rejected");
  check(why.find("48") != std::string::npos, "message names the expected byte count");
  check(why.find("[1,3,4]") != std::string::npos, "message names the shape");
  check(why.find("float32") != std::string::npos, "message names the dtype");

  const std::string ok = whyOf(viewOf(data, 48, shape, DType::Float32));
  check(ok == "ok", "48 bytes for the same shape passes");
}

void testShapeRejections() {
  float data[4] = {};
  check(whyOf(viewOf(nullptr, 16, {-1, 4}, DType::Float32)) != "ok", "negative dimension");
  check(whyOf(viewOf(data, 16, {-4}, DType::Int32)) != "ok", "negative dimension, int32");

  // 2^40 * 2^40 overflows any 64-bit byte count.
  const std::string big =
      whyOf(viewOf(data, 16, {std::int64_t{1} << 40, std::int64_t{1} << 40}, DType::Float32));
  check(big != "ok", "overflowing product is rejected, not wrapped");
  check(big.find("overflow") != std::string::npos, "message says overflow");
}

void testNullWithBytes() {
  float data[4] = {};
  check(whyOf(viewOf(nullptr, 16, {4}, DType::Float32)) != "ok", "null data with bytes");
  check(whyOf(viewOf(data, 16, {4}, DType::Float32)) == "ok", "same shape with real data");
}

void testEveryDtypeRoundTrips() {
  const DType all[] = {DType::Float32, DType::Float16, DType::Float64, DType::Int8,
                       DType::UInt8,   DType::Int16,   DType::UInt16,  DType::Int32,
                       DType::UInt32,  DType::Int64,   DType::Bool};
  for (const DType dtype : all) {
    std::vector<std::int64_t> shape{2};
    char buffer[16] = {};
    std::size_t bytes = 0;
    TensorView view = viewOf(buffer, 0, shape, dtype);
    const bool sized = view.byteSize(bytes);
    check(sized, std::string("byteSize for ") + toString(dtype));
    if (!sized) {
      continue;
    }
    view.bytes = bytes;
    std::string why;
    check(view.validate(why), std::string("round trip for ") + toString(dtype) +
                                 (why.empty() ? "" : " (" + why + ")"));
  }
}

void testVersionIsNpmVersion() {
  const char* version = nativeApiVersion();
  check(version != nullptr && std::strlen(version) > 0, "version is not empty");
  const std::string text = version == nullptr ? "" : version;
  const std::size_t dots = static_cast<std::size_t>(std::count(text.begin(), text.end(), '.'));
  check(dots == 2, "version looks like x.y.z");
  // The value itself comes from package.json at configure time; the test pins
  // the shape so a package release cannot publish "0.3" or an empty string.
  check(text.find(' ') == std::string::npos, "version has no spaces");
}

void testVersionCheck() {
  // What JNI_OnLoad calls on Android: a consumer bakes the version it built
  // against, and the loaded library answers for itself.
  check(apiVersionMatches(nativeApiVersion()), "own version matches");
  check(apiVersionMatches(nullptr), "no expectation always matches");
  check(!apiVersionMatches("0.0.1"), "a foreign version is rejected");
  check(!apiVersionMatches(""), "an empty expectation is rejected");
  // Without NITRO_ONNX_CORE_EXPECTED_VERSION the header is a no-op, which is
  // the case for statically linked builds (iOS pods, host tests).
  check(apiVersionCompatible(), "no baked expectation accepts anything");
}

void testNativeResultCarriesMessage() {
  NativeResult<std::size_t> ok_result = std::size_t{7};
  check(std::holds_alternative<std::size_t>(ok_result), "success alt");

  NativeResult<std::size_t> failed = NativeError{Error::Code::InvalidArgument, "shape [1,3,4]"};
  check(std::holds_alternative<NativeError>(failed), "error alt");
  check(std::get<NativeError>(failed).message == "shape [1,3,4]", "message survives");
  check(std::get<NativeError>(failed).code == Error::Code::InvalidArgument, "code survives");

  NativeStatus status_ok = std::monostate{};
  check(std::holds_alternative<std::monostate>(status_ok), "void success alt");
}

}  // namespace

int main() {
  testValidViews();
  testByteMismatch();
  testShapeRejections();
  testNullWithBytes();
  testEveryDtypeRoundTrips();
  testVersionIsNpmVersion();
  testVersionCheck();
  testNativeResultCarriesMessage();

  if (failures == 0) {
    std::printf("nitro_onnx_contract_tests: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "nitro_onnx_contract_tests: %d failure(s)\n", failures);
  return 1;
}
