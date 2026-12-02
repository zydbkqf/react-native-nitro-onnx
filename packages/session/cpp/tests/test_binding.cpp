// ------------------------------------------------------------------------------
// Checks the marshalling rules the session binding depends on.
//
// These are deliberately runtime-free: the tricks that go wrong here are shape
// arithmetic and byte-length agreement, not ONNX Runtime calls, so the test
// builds and runs without a model or a runtime binary.
// ------------------------------------------------------------------------------
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "TensorMarshalling.hpp"
#include "nitro_onnx/core/native_api_version.hpp"
#include "nitro_onnx/session/native_session.hpp"

using namespace margelo::nitro::onnx::session;
using namespace nitro_onnx;

namespace {

int failures = 0;

void check(bool condition, const std::string& what) {
  if (!condition) {
    std::printf("FAIL: %s\n", what.c_str());
    ++failures;
  }
}

template <typename Fn>
bool throwsInvalidArgument(Fn&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

const std::vector<TensorDType> kAllDtypes = {
    TensorDType::FLOAT32, TensorDType::FLOAT16, TensorDType::FLOAT64, TensorDType::INT8,
    TensorDType::UINT8,   TensorDType::INT16,   TensorDType::UINT16,  TensorDType::INT32,
    TensorDType::UINT32,  TensorDType::INT64,   TensorDType::BOOL};

void dtypeRoundTrips() {
  for (TensorDType dtype : kAllDtypes) {
    const auto native = toCoreDType(dtype);
    check(fromCoreDType(native) == dtype, "dtype round trip");
    // Both enumerations have to agree on element size, otherwise the byte
    // length check would accept a payload core then rejects.
    const size_t size = core::elementSize(native);
    check(size > 0, "elementSize is positive");
    check(size == 1 || size == 2 || size == 4 || size == 8, "elementSize is a power of two");
  }
  check(core::elementSize(toCoreDType(TensorDType::FLOAT32)) == 4, "float32 is 4 bytes");
  check(core::elementSize(toCoreDType(TensorDType::INT64)) == 8, "int64 is 8 bytes");
  check(core::elementSize(toCoreDType(TensorDType::BOOL)) == 1, "bool is 1 byte");
}

void shapesConvert() {
  const std::vector<double> js{1, 3, 4, 4};
  const auto native = toCoreShape(js);
  check(native.size() == 4 && native[0] == 1 && native[3] == 4, "shape order is preserved");
  check(toJsShape(native) == js, "shape round trip");

  // A dynamic dimension survives both directions; it is metadata, not data.
  check(toJsShape({2, -1, 8})[1] == -1.0, "dynamic dimension is preserved");

  check(toCoreShape({}).empty(), "scalar shape is an empty vector");
  check(throwsInvalidArgument([] { toCoreShape({1.5}); }), "fractional dimension is rejected");
  check(throwsInvalidArgument([] { toCoreShape({-3}); }), "negative dimension is rejected");
  // A dimension of 0 is legal (an empty tensor), it is only negative ones that are not.
  check(toCoreShape({0, 4})[0] == 0, "zero dimension is accepted");
}

void stageCopiesBytesAndValidates() {
  std::vector<float> pixels(12);  // 1x3x4
  for (size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<float>(i);
  }
  const auto staged = stage("input", TensorDType::FLOAT32, {1, 3, 4}, pixels.data(),
                            pixels.size() * sizeof(float));
  check(staged.name == "input", "name is kept");
  check(staged.shape == std::vector<int64_t>({1, 3, 4}), "shape is staged");
  check(staged.bytes.size() == pixels.size() * sizeof(float), "every byte is copied");
  check(std::memcmp(staged.bytes.data(), pixels.data(), staged.bytes.size()) == 0,
        "copied bytes match the source");
}

void stageRejectsWrongLength() {
  std::vector<float> tooShort(3);
  check(throwsInvalidArgument([&] {
          stage("logits", TensorDType::FLOAT32, {1, 3, 4}, tooShort.data(),
                tooShort.size() * sizeof(float));
        }),
        "short payload is rejected");

  try {
    stage("logits", TensorDType::FLOAT32, {1, 3, 4}, tooShort.data(),
          tooShort.size() * sizeof(float));
  } catch (const std::invalid_argument& error) {
    const std::string message = error.what();
    check(message.find("logits") != std::string::npos, "error names the tensor");
    check(message.find("48") != std::string::npos, "error states the expected byte count");
  }
}

void stageHandlesEmptyTensors() {
  const auto empty = stage("mask", TensorDType::FLOAT32, {0, 4}, nullptr, 0);
  check(empty.bytes.empty(), "zero-sized tensor stages zero bytes");

  // A scalar still carries its single element.
  float scalar = 1.5f;
  const auto stagedScalar = stage("scale", TensorDType::FLOAT32, {}, &scalar, sizeof(float));
  check(stagedScalar.shape.empty() && stagedScalar.bytes.size() == sizeof(float),
        "scalar is one element with an empty shape");
}

void coreDtypeNamesAreInformative() {
  check(std::string(core::toString(core::DType::Float32)) == "float32", "core dtype name");
}

}  // namespace

// The native API header is included above on purpose: this translation unit
// links without the Nitro runtime, so compiling is the check that the contract
// header stays independent of it. Calling the accessor needs HybridObject's
// virtual base symbols, which only the app build has.
void nativeHandleBasics() {
  const char* version = nitro_onnx::core::nativeApiVersion();
  check(version != nullptr && std::strlen(version) > 0, "native api version is present");
  check(version != nullptr && std::strchr(version, '.') != nullptr,
        "native api version looks like a package version");
}

int main() {
  dtypeRoundTrips();
  shapesConvert();
  stageCopiesBytesAndValidates();
  stageRejectsWrongLength();
  stageHandlesEmptyTensors();
  coreDtypeNamesAreInformative();
  nativeHandleBasics();

  if (failures == 0) {
    std::printf("OK: session binding marshalling checks passed\n");
    return 0;
  }
  std::printf("%d check(s) failed\n", failures);
  return 1;
}
