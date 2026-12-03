#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <vector>

#include "nitro_onnx/models/db_detection.hpp"
#include "nitro_onnx/models/error.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* message) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
  }
}

bool near(float a, float b, float tolerance = 1.0f) { return std::fabs(a - b) <= tolerance; }

bool throwsCode(const std::function<void()>& body, nitro_onnx::models::Error::Code expected) {
  try {
    body();
  } catch (const nitro_onnx::models::Error& error) {
    return error.code() == expected;
  }
  return false;
}

nitro_onnx::core::TensorView viewOf(const std::vector<float>& values,
                                    std::vector<std::int64_t> shape) {
  nitro_onnx::core::TensorView view;
  view.data = values.data();
  view.bytes = values.size() * sizeof(float);
  view.shape = std::move(shape);
  view.dtype = nitro_onnx::core::DType::Float32;
  return view;
}

nitro_onnx::vision::ImageGeometry identity(int width, int height) {
  return nitro_onnx::vision::ImageGeometry::fromAffine(width, height, width, height, 1.0f, 1.0f,
                                                       0.0f, 0.0f);
}

void fillRect(std::vector<float>& map, int width, int x0, int y0, int x1, int y1, float value) {
  for (int y = y0; y < y1; ++y) {
    for (int x = x0; x < x1; ++x) {
      map[static_cast<std::size_t>(y) * width + x] = value;
    }
  }
}

}  // namespace

int main() {
  using nitro_onnx::models::detectPaddleDb;
  using nitro_onnx::models::DbDetectionOptions;

  // One filled rectangle becomes one quad, expanded by unclip, with score 0.9.
  {
    constexpr int width = 40;
    constexpr int height = 24;
    std::vector<float> map(static_cast<std::size_t>(width) * height, 0.1f);
    fillRect(map, width, 6, 6, 28, 18, 0.9f);

    DbDetectionOptions options;
    options.scoreThreshold = 0.3f;
    const auto detections = detectPaddleDb(viewOf(map, {1, 1, height, width}), identity(width, height),
                                          options);
    check(detections.size() == 1, "one connected component");
    check(near(detections[0].score, 0.9f, 1e-4f), "score is the mean probability");
    check(detections[0].quad.has_value(), "DB detections carry a quad");
    check(detections[0].box.x0 < 6.0f && detections[0].box.y0 < 6.0f,
          "unclip grows the rectangle");
    check(detections[0].box.x1 > 27.0f && detections[0].box.y1 > 17.0f, "unclip grows both sides");
    const auto& q = *detections[0].quad;
    check(q.p0.y <= q.p1.y && q.p0.x <= q.p3.x, "quad starts near top-left and goes clockwise");
  }

  // Two disjoint rectangles stay two detections.
  {
    constexpr int width = 60;
    constexpr int height = 30;
    std::vector<float> map(static_cast<std::size_t>(width) * height, 0.0f);
    fillRect(map, width, 4, 4, 20, 14, 0.8f);
    fillRect(map, width, 34, 16, 54, 26, 0.7f);
    const auto detections = detectPaddleDb(viewOf(map, {1, height, width}), identity(width, height));
    check(detections.size() == 2, "two components");
    check(detections[0].score > detections[1].score, "best score first");
  }

  // Letterbox geometry maps the map-space quad back into source pixels.
  {
    const nitro_onnx::vision::ImageGeometry geometry =
        nitro_onnx::vision::ImageGeometry::fromAffine(1920, 1080, 640, 640, 640.0f / 1920.0f,
                                                      640.0f / 1920.0f, 0.0f, 140.0f);
    constexpr int width = 640;
    constexpr int height = 640;
    std::vector<float> map(static_cast<std::size_t>(width) * height, 0.0f);
    fillRect(map, width, 300, 300, 340, 340, 0.9f);
    const auto detections =
        detectPaddleDb(viewOf(map, {1, 1, height, width}), geometry);
    check(detections.size() == 1, "one letterboxed component");
    // map center 320 -> source x 960, y (320-140)/scale = 540.
    check(near((detections[0].box.x0 + detections[0].box.x1) * 0.5f, 960.0f, 20.0f),
          "x maps through the scale");
    check(near((detections[0].box.y0 + detections[0].box.y1) * 0.5f, 540.0f, 20.0f),
          "y subtracts letterbox padding");
  }

  // Thresholding and degenerate components.
  {
    constexpr int width = 10;
    constexpr int height = 10;
    std::vector<float> map(static_cast<std::size_t>(width) * height, 0.2f);
    map[0] = 0.31f;
    const auto detections = detectPaddleDb(viewOf(map, {1, 1, height, width}), identity(width, height));
    check(detections.empty(), "a one-pixel component is below minSize");
  }

  // Non-finite probability maps are a model bug, not a detection.
  {
    std::vector<float> map(4, 0.0f);
    map[0] = std::numeric_limits<float>::quiet_NaN();
    check(throwsCode(
        [&] { detectPaddleDb(viewOf(map, {1, 1, 2, 2}), identity(2, 2)); },
        nitro_onnx::models::Error::Code::UnsupportedOutput),
        "non-finite map rejected");
  }

  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("ok\n");
  return 0;
}
