// Desktop builds ship no dictionary tree: the standalone tests and the CMake
// targets are used to exercise the asset layer itself, not to serve a jieba
// dictionary. Returning "not available" is a real answer here, and it is the one
// that keeps every desktop test honest about which path it actually opened.

#include "assets/bundled_assets.hpp"

namespace nitro::onnx::text::assets {

BundledSource openBundledSource() {
  BundledSource source;
  source.error = "desktop builds do not package text assets";
  return source;
}

}  // namespace nitro::onnx::text::assets