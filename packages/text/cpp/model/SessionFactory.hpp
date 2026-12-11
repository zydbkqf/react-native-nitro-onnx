#pragma once

#include <memory>

#include "ModelContract.hpp"
// The ModelPath struct comes from nitrogen; this header is public inside the
// pod, so it has to pull the generated declaration itself.
#include "ModelPath.hpp"

#include "nitro_onnx/session/native_session.hpp"

namespace nitro::onnx::text {

// Everything a text task needs from one model file. The metadata is a copy, so
// a later unload of the session cannot invalidate a contract check.
struct LoadedModelSession {
  std::shared_ptr<::nitro_onnx::session::NativeSession> session;
  ::nitro_onnx::core::ModelMetadata metadata;
};

// Reads the model through a `ModelPath` and builds a CPU session, serialized so
// two runs on one object follow ONNX Runtime's per-session thread-safety
// contract without the object having to queue. Throws
// TextException(MODEL_LOAD_FAILED) with the runtime's own message.
LoadedModelSession loadTextModelSession(const ::margelo::nitro::onnx::text::ModelPath& path);

// Same, from bytes the caller already holds. A caller that publishes a digest of
// the model it loaded must use this overload: hashing a second read of the same
// path proves nothing about the file the session actually parsed, and provenance
// exists precisely to answer "which bytes produced this inference".
LoadedModelSession loadTextModelSession(const std::string& bytes);

}  // namespace nitro::onnx::text
