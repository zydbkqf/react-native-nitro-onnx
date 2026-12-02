// ------------------------------------------------------------------------------
// Binding-level checks that do not need a Nitro runtime.
//
// The module itself cannot be constructed outside an app (HybridObject's vtable
// lives in react-native-nitro-modules), so what is verifiable here is the part
// that is usually wrong: the generated-type conversions, and the row-wise
// snapshot that turns a JS-owned image into one this package can hand to a
// worker.
// ------------------------------------------------------------------------------
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "BindingConversions.hpp"

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

}  // namespace

int main() {
  using namespace margelo::nitro::onnx::integration;
  namespace core = nitro_onnx::core;
  namespace nv = nitro_onnx::vision;

  // Every element type the model can declare has a JavaScript name.
  check(toJsDType(core::DType::Float32) == TensorDType::FLOAT32, "float32 maps");
  check(toJsDType(core::DType::UInt8) == TensorDType::UINT8, "uint8 maps");
  check(toJsDType(core::DType::Bool) == TensorDType::BOOL, "bool maps");

  // Shapes cross as plain numbers; int64 is the native truth and JS only ever
  // sees doubles, so the conversion must not narrow a dimension.
  check(toJsShape({1, 3, 224, 224}) == std::vector<double>({1, 3, 224, 224}), "nchw shape maps");
  check(toJsShape({}).empty(), "scalar shape maps");

  // A padded source: 2 rows of 3 RGB pixels with a 12-byte stride. The snapshot
  // must drop the padding, not copy it as if it were pixels.
  std::array<std::uint8_t, 24> padded{};
  for (std::int32_t row = 0; row < 2; ++row) {
    for (std::int32_t i = 0; i < 9; ++i) {
      padded[static_cast<std::size_t>(row) * 12 + static_cast<std::size_t>(i)] =
          static_cast<std::uint8_t>(row * 9 + i + 1);
    }
    // Three bytes of tail padding per row, deliberately not zero.
    padded[static_cast<std::size_t>(row) * 12 + 9] = 0xEE;
    padded[static_cast<std::size_t>(row) * 12 + 10] = 0xEE;
    padded[static_cast<std::size_t>(row) * 12 + 11] = 0xEE;
  }

  auto owner = std::make_shared<std::array<std::uint8_t, 24>>(padded);
  nv::ImageView view;
  view.width = 3;
  view.height = 2;
  view.format = nv::PixelFormat::RGB888;
  view.planeCount = 1;
  view.planes[0] = nv::ImagePlaneT<const std::uint8_t>{owner->data(), owner->size(), 12, 3, 3, 2};

  // Host hosting is what a JS-owned buffer looks like; the handle keeps the owner
  // alive, the snapshot is what makes it readable from another thread.
  auto handle = nv::nativeImage(
      std::make_shared<const nv::ImageBuffer>(nv::ImageBuffer::adopt(view, owner)),
      nv::PixelHosting::Host);
  auto copy = snapshot(*handle);
  const nv::ImageView& copied = copy->view();
  check(copy->hosting() == nv::PixelHosting::Native, "snapshot becomes a native image");
  check(copied.width == 3 && copied.height == 2, "snapshot keeps the extent");
  check(copied.planes[0].rowStride >= 9, "snapshot gets an aligned stride");

  bool pixelsMatch = true;
  for (std::int32_t row = 0; row < 2 && pixelsMatch; ++row) {
    pixelsMatch = std::memcmp(copied.planes[0].data + static_cast<std::size_t>(row) * copied.planes[0].rowStride,
                              padded.data() + static_cast<std::size_t>(row) * 12, 9) == 0;
  }
  check(pixelsMatch, "snapshot copies row bytes without the padding");

  bool paddingDropped = true;
  for (std::int32_t row = 0; row < 2 && paddingDropped; ++row) {
    for (std::size_t byte = 9; byte < copied.planes[0].rowStride; ++byte) {
      if (copied.planes[0].data[static_cast<std::size_t>(row) * copied.planes[0].rowStride + byte] ==
          0xEE) {
        paddingDropped = false;
      }
    }
  }
  check(paddingDropped, "snapshot does not carry the source padding");

  check(failures == 0, "all binding conversion checks passed");
  if (failures != 0) {
    std::fprintf(stderr, "%d checks failed\n", failures);
    return 1;
  }
  std::printf("OK: integration binding conversion checks passed\n");
  return 0;
}
