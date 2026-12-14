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
// The two entry points, split by one question: does the object publish a digest
// of the bytes it parsed? That question admits no third answer, so there is no
// convenience overload that hides it - an object either hands over the buffer it
// hashed or says out loud that nothing was hashed.
//
// From bytes the caller already holds. Required by anything that reports a
// digest: hashing a second read of the same path proves nothing about the file
// the session actually parsed, and provenance exists precisely to answer "which
// bytes produced this inference". The cost is that the artifact must be a single
// file - weights in external data cannot be resolved from bytes, because there
// is no directory for their `location` entries - so such a model is refused with
// that sentence instead of the runtime's path wording.
LoadedModelSession loadTextModelSession(const std::string& bytes, const ModelConfig& config);

// From a `ModelPath`, so ONNX Runtime reads the file (and any external-data
// shards next to it) itself. Only for objects that publish no digest: the buffer
// the session parsed is then not the buffer anyone hashed, which is exactly what
// the bytes overload exists to prevent. What it buys is sharded artifacts and no
// second copy of a multi-hundred-megabyte graph in the app's heap.
//
// A missing file is still MODEL_LOAD_FAILED (the caller asked for a model, not
// for a path check) and `base: 'asset'` off Android is still CONFIG_INVALID, so
// switching an object onto this overload does not move its error codes.
LoadedModelSession loadTextModelSessionFromFile(
    const ::margelo::nitro::onnx::text::ModelPath& path, const ModelConfig& config);

}  // namespace nitro::onnx::text
