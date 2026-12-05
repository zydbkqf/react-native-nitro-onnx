#pragma once

#include <memory>

#include "nitro_onnx/session/native_session.hpp"

namespace nitro_onnx::session {

// Decorates a NativeSession so every run() on the same model is serialized.
//
// CPU EP tolerates concurrent Run calls, but NNAPI, QNN and CoreML do not all
// guarantee it. Batch and queues provide throughput; a second session is the
// explicit way to run two inferences in parallel. The wrapper is safe to hand
// to several worker threads: the mutex is inside the session, not the caller.
NITRO_ONNX_SESSION_API std::shared_ptr<NativeSession> serializedSession(std::shared_ptr<NativeSession> session);

}  // namespace nitro_onnx::session
