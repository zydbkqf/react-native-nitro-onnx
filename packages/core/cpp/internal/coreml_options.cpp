#include "internal/coreml_options.hpp"

namespace nitro_onnx::core::detail {

CoremlLegacyFlags coremlLegacyFlags(const std::vector<ProviderOption>& options) {
  CoremlLegacyFlags result;
  for (const auto& option : options) {
    if (option.key == "ModelFormat") {
      if (option.value == "MLProgram") {
        result.flags |= kCoremlFlagCreateMlProgram;
      } else if (option.value != "NeuralNetwork") {
        result.unsupported = option.key + "=" + option.value;
        return result;
      }
    } else {
      result.unsupported = option.key;
      return result;
    }
  }
  result.ok = true;
  return result;
}

}  // namespace nitro_onnx::core::detail
