#include <cstdio>
#include <cstdint>
#include <vector>

#include "nitro_onnx/vision/tensor_buffer.hpp"
#include "nitro_onnx/models/document.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* what) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", what);
  }
}

nitro_onnx::core::TensorView viewOf(nitro_onnx::vision::TensorBuffer& buffer) {
  nitro_onnx::core::TensorView view;
  view.data = buffer.data();
  view.bytes = buffer.byteSize();
  view.shape = buffer.shape();
  view.dtype = buffer.dtype();
  return view;
}

nitro_onnx::vision::ImageGeometry geometry(int width, int height) {
  return nitro_onnx::vision::ImageGeometry::fromAffine(width, height, width, height, 1.0f, 1.0f,
                                                       0.0f, 0.0f);
}

}  // namespace

int main() {
  using nitro_onnx::core::DType;
  using nitro_onnx::vision::TensorBuffer;
  using nitro_onnx::core::TensorView;
  using nitro_onnx::models::DocumentMaskOptions;
  using nitro_onnx::models::DocumentQuadOptions;
  using nitro_onnx::models::detectDocumentMask;
  using nitro_onnx::models::detectDocumentQuad;

  TensorBuffer direct = TensorBuffer::alloc({1, 4, 2}, DType::Float32);
  float* values = static_cast<float*>(direct.mutableData());
  const float corners[8] = {0.1f, 0.2f, 0.9f, 0.2f, 0.9f, 0.8f, 0.1f, 0.8f};
  for (int i = 0; i < 8; ++i) {
    values[i] = corners[i];
  }
  const auto directResult = detectDocumentQuad(
      viewOf(direct), geometry(100, 100), DocumentQuadOptions{});
  check(directResult.has_value(), "direct quad is returned");
  check(directResult->quad->p0.x == 10.0f && directResult->quad->p0.y == 20.0f,
        "direct quad maps normalized corner to source");
  check(directResult->box.x1 > directResult->box.x0, "direct quad has bounds");
  check(!directResult->keypoints.has_value(), "document quad has no keypoints");

  TensorBuffer mask = TensorBuffer::alloc({1, 1, 10, 10}, DType::Float32);
  float* probabilities = static_cast<float*>(mask.mutableData());
  for (int y = 2; y < 8; ++y) {
    for (int x = 3; x < 9; ++x) {
      probabilities[y * 10 + x] = 1.0f;
    }
  }
  const auto maskResult =
      detectDocumentMask(viewOf(mask), geometry(10, 10), DocumentMaskOptions{0.5f, 1});
  check(maskResult.has_value(), "document mask produces a quad");
  check(maskResult->quad->p0.x < 4.0f && maskResult->quad->p1.x > 8.0f,
        "document mask extrema span the rectangle");
  check(maskResult->box.x1 - maskResult->box.x0 >= 5.0f, "document mask box covers the component");

  // DocTR / DB exports raw logits, and a multi-channel head must read channel 0.
  TensorBuffer logits = TensorBuffer::alloc({1, 2, 10, 10}, DType::Float32);
  float* raw = static_cast<float*>(logits.mutableData());
  for (int i = 0; i < 200; ++i) {
    raw[i] = -8.0f;
  }
  for (int y = 2; y < 8; ++y) {
    for (int x = 3; x < 9; ++x) {
      raw[y * 10 + x] = 8.0f;
    }
  }
  const auto logitsResult = detectDocumentMask(
      viewOf(logits), geometry(10, 10), DocumentMaskOptions{0.5f, 1});
  check(logitsResult.has_value(), "sigmoid logits produce a quad");
  check(logitsResult->quad->p0.x < 4.0f && logitsResult->quad->p1.x > 8.0f,
        "logits quad spans the foreground rectangle");

  TensorBuffer empty = TensorBuffer::alloc({1, 1, 10, 10}, DType::Float32);
  const auto emptyResult =
      detectDocumentMask(viewOf(empty), geometry(10, 10), DocumentMaskOptions{0.5f, 1});
  check(!emptyResult.has_value(), "empty document mask returns nothing");

  if (failures == 0) {
    std::printf("document tests passed\n");
  }
  return failures == 0 ? 0 : 1;
}
