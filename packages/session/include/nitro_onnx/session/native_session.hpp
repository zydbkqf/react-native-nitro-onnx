#pragma once

#include <memory>
#include <string>
#include <vector>

#include "nitro_onnx/core/metadata.hpp"
#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"

namespace margelo::nitro::onnx::session {
class HybridSessionSpec;
}

namespace nitro_onnx::session {

// The native face of a session, for packages that orchestrate inference without
// crossing JavaScript.
//
// Why this exists at all: `HybridSessionSpec` only offers `run(...) ->
// Promise<vector<TensorData>>`, so a caller inside C++ cannot get a synchronous
// answer, and every frame pays an ArrayBuffer round trip. This interface is
// synchronous, borrows its inputs, and hands back tensors ONNX Runtime owns.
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

  // Synchronous, on the calling thread, no internal dispatch. `views` are
  // borrowed: their bytes must stay alive and untouched until this returns.
  // An empty `outputNames` means every model output, in metadata order.
  virtual core::NativeResult<std::vector<core::Tensor>> run(
      const std::vector<std::string>& names,
      const std::vector<core::TensorView>& views,
      const std::vector<std::string>& outputNames) const = 0;
};

// Bridge from the JavaScript object to the native one. Returns null when the
// object is not a session this package created; the cast happens here, where
// the concrete type's type information is the canonical one.
std::shared_ptr<NativeSession> nativeSession(
    const std::shared_ptr<margelo::nitro::onnx::session::HybridSessionSpec>& session);

}  // namespace nitro_onnx::session
