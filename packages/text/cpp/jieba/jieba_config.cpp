#include "jieba/jieba_config.hpp"

#include <string>

#include "TextErrors.hpp"
#include "assets/bundled_assets.hpp"
#include "platform/ModelBytes.hpp"

namespace nitro::onnx::text {

JiebaLoadPaths resolveJiebaPaths(const std::optional<::margelo::nitro::onnx::text::JiebaDictionary>& config,
                                 const char* component) {
  JiebaLoadPaths paths;
  if (config.has_value()) {
    paths.dict = platform::resolveModelPath(config->dict, "jieba.dict");
    paths.hmm = platform::resolveModelPath(config->hmm, "jieba.hmm");
    if (config->userDict.has_value()) {
      paths.userDict = platform::resolveModelPath(config->userDict.value(), "jieba.userDict");
    }
    return paths;
  }

  try {
    const assets::BundledJieba bundled = assets::BundledAssets::jieba();
    paths.dict = bundled.dict;
    paths.hmm = bundled.hmm;
  } catch (const TextException& error) {
    // The component name is prepended so the message says which call needed the
    // dictionary: with three consumers, "config.jieba is missing" alone does not
    // tell the caller where to put it back.
    throw TextException(error.code(), std::string(component) + ": " + error.what());
  }
  return paths;
}

}  // namespace nitro::onnx::text