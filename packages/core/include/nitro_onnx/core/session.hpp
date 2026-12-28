#pragma once

#include <memory>
#include <string>
#include <vector>

#include "nitro_onnx/core/export.hpp"
#include "nitro_onnx/core/execution_evidence.hpp"
#include "nitro_onnx/core/metadata.hpp"
#include "nitro_onnx/core/session_options.hpp"
#include "nitro_onnx/core/tensor.hpp"

namespace nitro_onnx::core {

namespace detail {
struct SessionImpl;
}

// Move-only. Handles can be transferred across threads; ONNX Runtime objects
// carry no thread affinity, but destruction must not race with a running
// run() and concurrent run() calls on one session follow ONNX Runtime's own
// thread-safety contract (callers that need serialization do it themselves).
//
// A moved-from Session may only be destroyed or assigned to; every other call
// throws InvalidArgument.
class NITRO_ONNX_CORE_API Session {
public:
  // Model bytes are only needed during construction; ONNX Runtime parses them
  // and does not keep the caller's buffer. Throws ModelLoadFailed.
  Session(const std::string& modelPath, const SessionOptions& options);
  Session(const void* modelBytes, size_t modelSize, const SessionOptions& options);

  Session(Session&& other) noexcept;
  Session& operator=(Session&& other) noexcept;

  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  ~Session();

  const ModelMetadata& metadata() const;

  // Execution providers ONNX Runtime attributes to the model's inputs and
  // outputs (SessionGetEpDeviceForInputs/Outputs). This is evidence, not a
  // full node-level partition report: a model split between QNN and CPU may
  // still list both, and an intermediate partition is not attributed. Empty
  // when ONNX Runtime exposes no device for the session.
  const std::vector<std::string>& activeProviders() const;

  // Explicitly end profiling and read the trace back. Idempotent: a second
  // call does not reread the trace. No-op when profiling was disabled.
  void finishProfiling();

  // Node-level execution evidence per requested EP. Call finishProfiling()
  // first: before that, or when profiling was disabled, each entry reports
  // NotCollected. A readback/parse failure reports AssignmentNotVerified with
  // the failure reason in `reason`.
  std::vector<ExecutionEvidence> executionEvidence() const;

  // Synchronous. Validates names, count, dtype, rank and fixed dimensions
  // against metadata before calling ONNX Runtime. An empty outputNames means
  // every model output, in metadata order.
  std::vector<Tensor> run(const std::vector<std::string>& inputNames,
                          const std::vector<Tensor>& inputs,
                          const std::vector<std::string>& outputNames) const;

private:
  void initialize();

  std::unique_ptr<detail::SessionImpl> impl_;
};

}  // namespace nitro_onnx::core
