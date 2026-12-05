#include "nitro_onnx/vision/frame_source.hpp"

namespace nitro_onnx::vision {

// Key function for IFrameLease. Keeping this out of line is what guarantees a
// single vtable/typeinfo definition, which is what makes dynamic_cast across
// two shared libraries work; see the visibility audit report.
IFrameLease::~IFrameLease() = default;

}  // namespace nitro_onnx::vision
