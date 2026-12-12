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
//
// The artifact must be a single file. Weights kept in external data cannot be
// resolved from bytes - there is no directory for their `location` entries - so
// such a model is refused with that sentence instead of the runtime's path
// wording. Anything that reports a digest depends on this: the bytes hashed and
// the bytes parsed must be the same buffer.
LoadedModelSession loadTextModelSession(const ::margelo::nitro::onnx::text::ModelPath& path);

// Same, from bytes the caller already holds. A caller that publishes a digest of
// the model it loaded must use this overload: hashing a second read of the same
// path proves nothing about the file the session actually parsed, and provenance
// exists precisely to answer "which bytes produced this inference".
LoadedModelSession loadTextModelSession(const std::string& bytes);

// Opens the model by path, so ONNX Runtime reads the file (and any external-data
// shards next to it) itself. Only for objects that publish no digest: the buffer
// the session parsed is then not the buffer anyone hashed, which is exactly what
// the bytes overload exists to prevent. What it buys is sharded artifacts and no
// second copy of a multi-hundred-megabyte graph in the app's heap.
//
// A missing file is still MODEL_LOAD_FAILED (the caller asked for a model, not
// for a path check) and `base: 'asset'` off Android is still CONFIG_INVALID, so
// switching an object onto this overload does not move its error codes.
LoadedModelSession loadTextModelSessionFromFile(
    const ::margelo::nitro::onnx::text::ModelPath& path);

}  // namespace nitro::onnx::text
