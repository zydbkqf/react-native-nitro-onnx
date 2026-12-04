// ------------------------------------------------------------------------------
// Binding-level checks that do not need a Nitro runtime.
//
// The objects themselves cannot be constructed outside an app (HybridObject's
// vtable lives in react-native-nitro-modules), so what is verifiable here is the
// part that is usually wrong: the generated-type conversions, and the synthetic
// source view that lets a pipeline compile before its first frame.
// ------------------------------------------------------------------------------
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

#include "SessionOptions.hpp"
#include "VisionConversions.hpp"

#include "nitro_onnx/vision/preprocess.hpp"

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
  using namespace margelo::nitro::onnx::vision;

  // Every spec enum has a native counterpart and back.
  check(toNativePixelFormat(PixelFormat::NV21) == nv::PixelFormat::NV21, "nv21 maps");
  check(toJsPixelFormat(nv::PixelFormat::BGRA8888) == PixelFormat::BGRA8888, "bgra maps back");
  check(toNativeLayout(TensorLayout::NHWC) == nv::TensorLayout::NHWC, "nhwc maps");

  // `provider` is the short form of one execution-provider preference. An
  // explicit session list must win because only it can carry EP options.
  {
    const auto coreml = toCoreOptions(std::nullopt, std::optional<std::string>("coreml"));
    check(coreml.executionProviders.size() == 1 &&
              coreml.executionProviders[0].name == "coreml" &&
              !coreml.executionProviders[0].required,
          "provider without session maps");

    SessionConfig explicitList;
    explicitList.executionProviders = std::vector<EpPreference>{
        EpPreference{"qnn", false, std::nullopt}};
    const auto explicitWins = toCoreOptions(explicitList, std::optional<std::string>("coreml"));
    check(explicitWins.executionProviders.size() == 1 &&
              explicitWins.executionProviders[0].name == "qnn",
          "executionProviders wins over provider");

    const auto empty = toCoreOptions(std::nullopt, std::optional<std::string>(""));
    check(empty.executionProviders.empty(), "empty provider adds no EP");
  }

  // Options: the three things easy to get wrong are crop edges (x/y/w/h ->
  // xyxy), the post-scale mean domain, and the layout default.
  PipelineConfig config;
  config.output = PipelineOutputSpec(224.0, 224.0, PixelFormat::RGB888, TensorLayout::NCHW);
  config.resizeMode = ResizeMode::FIT;
  config.interpolation = Interpolation::BILINEAR;
  config.crop = CropBox(10.0, 20.0, 30.0, 40.0);
  config.normalize = NormalizeConfig(std::optional<double>(1.0 / 255.0),
                                     std::optional<std::vector<double>>(std::vector<double>{
                                         0.485, 0.456, 0.406}),
                                     std::optional<std::vector<double>>(std::vector<double>{
                                         0.229, 0.224, 0.225}));
  const nv::PreprocessOptions options = toNativeOptions(config);
  check(options.outputWidth == 224 && options.outputHeight == 224, "output extent maps");
  check(options.resizeMode == nv::ResizeMode::Fit, "fit maps");
  check(options.crop.has_value() && options.crop->x0 == 10.0f && options.crop->x1 == 40.0f &&
            options.crop->y1 == 60.0f,
        "crop becomes xyxy");
  check(options.normalize.meanNormalized.size() == 3 &&
            options.normalize.stdNormalized.size() == 3,
        "normalize arrays map");

  // A fraction of a pixel is not an extent; truncating it would plan the wrong
  // geometry and every frame afterwards would be off by the remainder.
  bool rejected = false;
  try {
    toExtent(223.5, "width");
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  check(rejected, "fractional extent is rejected");

  // The synthetic view must survive the plan's own view validation, and the plan
  // it produces must describe the requested output.
  ImageSpec spec;
  spec.width = 1920.0;
  spec.height = 1080.0;
  spec.format = PixelFormat::BGRA8888;
  const nv::ImageView view = makeSpecView(spec);
  check(nv::checkView(view).ok(), "synthetic view passes checkView");
  const nv::PreprocessPlan plan = nv::PreprocessPlan::compile(view, options);
  check(plan.valid(), "plan compiles against the synthetic view");
  check(plan.output().shape == std::vector<std::int64_t>({1, 3, 224, 224}), "output is 1x3x224x224");
  check(plan.geometry().sourceWidth() == 1920 && plan.geometry().sourceHeight() == 1080,
        "geometry keeps the declared source extent");

  // A subsampled source compiles too, which is the camera path.
  ImageSpec yuvSpec;
  yuvSpec.width = 1081.0;
  yuvSpec.height = 777.0;
  yuvSpec.format = PixelFormat::NV12;
  const nv::ImageView yuvView = makeSpecView(yuvSpec);
  check(nv::checkView(yuvView).ok(), "synthetic NV12 view passes checkView");
  check(yuvView.planeCount == 2 && yuvView.planes[1].width == 541 && yuvView.planes[1].height == 389,
        "chroma planes round up for odd extents");

  if (failures == 0) {
    std::printf("OK: vision binding conversion checks passed\n");
  }
  return failures == 0 ? 0 : 1;
}
