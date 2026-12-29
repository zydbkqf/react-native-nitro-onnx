#pragma once

#include <memory>
#include <string>
#include <vector>

#include "nitro_onnx/core/execution_evidence.hpp"
#include "nitro_onnx/core/metadata.hpp"
#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/session/export.hpp"

namespace nitro_onnx::core {
class Session;
}  // namespace nitro_onnx::core

namespace nitro_onnx::session {

// The native face of a session, for packages that orchestrate inference without
// crossing JavaScript.
//
// This interface is synchronous, borrows its inputs, and hands back tensors
// ONNX Runtime owns; it exists so packages can orchestrate inference without
// crossing JavaScript or paying an ArrayBuffer round trip per frame.
//
// It is intentionally opaque: the concrete class lives in this package's .cpp,
// so `core::Session` never becomes part of another package's ABI. Callers hold a
// `shared_ptr` only.
class NativeSession {
 public:
  virtual ~NativeSession() = default;

  // String the package was compiled against. Compare it with your own
  // `core::nativeApiVersion()` before trusting any other call.
  virtual const char* apiVersion() const noexcept = 0;

  // Model metadata, for pre-flight checks before a frame is preprocessed.
  virtual const std::vector<core::TensorInfo>& inputs() const = 0;
  virtual const std::vector<core::TensorInfo>& outputs() const = 0;

  // Execution providers the loaded session attributes to its model inputs and
  // outputs (SessionGetEpDeviceForInputs/Outputs). Evidence, not a node-level
  // partition report: an EP on an endpoint does not prove the internal nodes
  // ran on it, and an intermediate partition is not attributed. Empty when
  // ONNX Runtime exposes no device for the session.
  virtual std::vector<std::string> activeProviders() const = 0;

  // End profiling and read the trace back, then expose node-level evidence.
  // Idempotent; no-op when profiling was disabled.
  virtual void finishProfiling() = 0;

  // Node-level execution evidence per requested EP. See core::ExecutionEvidence
  // for the state semantics; call finishProfiling() before reading this.
  virtual std::vector<core::ExecutionEvidence> executionEvidence() const = 0;

  // Atomically end profiling and read the evidence back in one step. The
  // default implementation finishes then reads separately; a serialized
  // wrapper overrides this to hold its run/profiling mutex across both steps so
  // no inference can be admitted between finishing the trace and reading it.
  virtual std::vector<core::ExecutionEvidence> finishProfilingAndGetEvidence() {
    finishProfiling();
    return executionEvidence();
  }

  // Synchronous, on the calling thread, no internal dispatch. `views` are
  // borrowed: their bytes must stay alive and untouched until this returns.
  // An empty `outputNames` means every model output, in metadata order.
  virtual core::NativeResult<std::vector<core::Tensor>> run(
      const std::vector<std::string>& names,
      const std::vector<core::TensorView>& views,
      const std::vector<std::string>& outputNames) const = 0;
};

// Wraps a live core::Session so callers depend on this interface, not on the
// concrete implementation or on core::Session's layout.
NITRO_ONNX_SESSION_API std::shared_ptr<NativeSession> coreBackedSession(std::shared_ptr<core::Session> session);

}  // namespace nitro_onnx::session
