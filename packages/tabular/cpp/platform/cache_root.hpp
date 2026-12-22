#pragma once

#include <string>

namespace nitro::onnx::tabular::platform {

// The platform writable directory under which a session-private MaterializedDir
// is created (§5.3). POSIX host: temp_directory_path(); Apple: NSTemporaryDirectory();
// Android: Application#getCacheDir(). Throws ModelLoadFailed if no writable root
// can be resolved.
std::string writableCacheRoot();

}  // namespace nitro::onnx::tabular::platform
