#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "nitro_onnx/models/model_preprocess.hpp"
#include "nitro_onnx/vision/error.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* message) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
  }
}

bool throwsInvalidArgument(const std::function<void()>& body) {
  try {
    body();
  } catch (const nitro_onnx::vision::Error& error) {
    return error.code() == nitro_onnx::vision::Error::Code::InvalidArgument;
  }
  return false;
}

bool throwsUnsupported(const std::function<void()>& body) {
  try {
    body();
  } catch (const nitro_onnx::vision::Error& error) {
    return error.code() == nitro_onnx::vision::Error::Code::UnsupportedOperation;
  }
  return false;
}

}  // namespace

int main() {
  using nitro_onnx::models::ModelPreprocess;
  using nitro_onnx::models::preprocessOptionsOf;
  using namespace nitro_onnx::vision;

  // A classifier: stretch to 224, ImageNet mean/std in the normalised domain.
  {
    ModelPreprocess spec;
    spec.width = 224;
    spec.height = 224;
    spec.resizeMode = ResizeMode::Stretch;
    spec.padValue = 0;
    spec.normalize.scale = 1.0f / 255.0f;
    spec.normalize.meanNormalized = {0.485f, 0.456f, 0.406f};
    spec.normalize.stdNormalized = {0.229f, 0.224f, 0.225f};

    const PreprocessOptions options = preprocessOptionsOf(spec);
    check(options.outputWidth == 224 && options.outputHeight == 224, "extent is carried over");
    check(options.resizeMode == ResizeMode::Stretch, "resize mode is carried over");
    check(options.outputFormat == PixelFormat::RGB888, "output format is RGB");
    check(options.layout == TensorLayout::NCHW, "layout is carried over");
    check(options.normalize.meanNormalized == spec.normalize.meanNormalized,
          "normalise mean is carried over unchanged");
  }

  // A detector: letterbox to 640 with no normalisation beyond x/255.
  {
    ModelPreprocess spec;
    spec.width = 640;
    spec.height = 640;

    const PreprocessOptions options = preprocessOptionsOf(spec);
    check(options.resizeMode == ResizeMode::Fit, "the detection default is letterbox");
    check(options.padValue == 114, "the pad value reaches the plan");
    check(options.normalize.meanNormalized.empty(), "no mean means x/255 only");
    check(options.normalize.scale == 1.0f / 255.0f, "the default scale is 1/255");
  }

  // The default pad of 114 is what YOLO wants; it must reach the plan unchanged.
  {
    ModelPreprocess spec;
    spec.width = 640;
    spec.height = 640;
    check(spec.padValue == 114, "letterbox pad defaults to 114");
    check(throwsInvalidArgument([&] {
      ModelPreprocess bad = spec;
      bad.padValue = 256;
      preprocessOptionsOf(bad);
    }), "a grey level outside 0..255 is rejected");
  }

  {
    ModelPreprocess spec;
    spec.width = 0;
    spec.height = 224;
    spec.padValue = 0;
    check(throwsInvalidArgument([&] { preprocessOptionsOf(spec); }),
          "a non-positive target extent is rejected");
  }

  // describe() is the diagnostic line, so it must name every field that matters.
  {
    ModelPreprocess spec;
    spec.width = 640;
    spec.height = 640;
    spec.layout = TensorLayout::NHWC;
    const std::string line = nitro_onnx::models::describe(spec);
    check(line.find("640x640") != std::string::npos, "describe names the extent");
    check(line.find("fit") != std::string::npos, "describe names the resize mode");
    check(line.find("pad 114") != std::string::npos, "describe names the pad value");
    check(line.find("NHWC") != std::string::npos, "describe names the layout");
  }

  if (failures == 0) {
    std::printf("models preprocess tests passed\n");
  }
  return failures == 0 ? 0 : 1;
}
