#include "nitro_onnx/models/model_preprocess.hpp"

#include <stdexcept>
#include <string>

#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::models {

namespace {

std::string formatVector(const std::vector<float>& values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (i != 0) {
      out += ", ";
    }
    out += std::to_string(values[i]);
  }
  return out + "]";
}

}  // namespace

vision::PreprocessOptions preprocessOptionsOf(const ModelPreprocess& spec) {
  if (spec.width <= 0 || spec.height <= 0) {
    throw vision::Error(vision::Error::Code::InvalidArgument,
                        "models: the preprocess target extent must be positive");
  }
  if (spec.padValue != 0) {
    // Not a stub: Vision pads with 0 today, and quietly returning options that
    // ignore this field would feed a model pixels its training pipeline never
    // produced. Loud until P3-1 threads the value through both the 8-bit and the
    // fused path.
    throw vision::Error(vision::Error::Code::UnsupportedOperation,
                        "models: padValue is not supported by PreprocessPlan yet (P3-1); "
                        "only a pad of 0 is representable");
  }

  vision::PreprocessOptions options;
  options.resizeMode = spec.resizeMode;
  options.outputWidth = spec.width;
  options.outputHeight = spec.height;
  options.interpolation = spec.interpolation;
  // RGB888 is the only channel order the models in scope take; a model that
  // wants BGR would set outputFormat itself once one exists.
  options.outputFormat = vision::PixelFormat::RGB888;
  options.layout = spec.layout;
  options.normalize = spec.normalize;
  return options;
}

std::string describe(const ModelPreprocess& spec) {
  const std::string resizeMode =
      spec.resizeMode == vision::ResizeMode::Stretch ? "stretch"
      : spec.resizeMode == vision::ResizeMode::Fit   ? "fit"
                                                     : "fill";
  std::string out = std::to_string(spec.width) + "x" + std::to_string(spec.height) + " " +
                    resizeMode + " pad " + std::to_string(spec.padValue) + " " +
                    (spec.layout == vision::TensorLayout::NCHW ? "NCHW" : "NHWC") + " ";
  if (spec.normalize.meanNormalized.empty()) {
    out += "scale " + std::to_string(spec.normalize.scale);
  } else {
    out += "mean " + formatVector(spec.normalize.meanNormalized) + " std " +
           formatVector(spec.normalize.stdNormalized) + " scale " +
           std::to_string(spec.normalize.scale);
  }
  return out;
}

}  // namespace nitro_onnx::models
