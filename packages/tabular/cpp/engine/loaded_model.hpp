#pragma once

#include <memory>

#include "nitro_onnx/core/metadata.hpp"
#include "nitro_onnx/session/native_session.hpp"

namespace nitro::onnx::tabular::engine {

// Everything one loaded model package owns from the core side. The metadata is
// a copy, so a later unload cannot invalidate a contract check that already
// ran. The session handle is opaque: the concrete core::Session never becomes
// part of this package's ABI (§13).
struct LoadedModelSession {
  std::shared_ptr<::nitro_onnx::session::NativeSession> session;
  ::nitro_onnx::core::ModelMetadata metadata;
  // Session-private materialization root (§5.3 / §5.4), held by type erasure so
  // this layer does not depend on the platform RAII type. Released with this
  // struct on unload, which removes the whole staged directory tree.
  std::shared_ptr<void> materializedDir;
};

}  // namespace nitro::onnx::tabular::engine
