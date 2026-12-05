#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/vision/export.hpp"
#include "nitro_onnx/vision/native_access.hpp"

namespace margelo::nitro {
class AnyMap;
}

namespace nitro_onnx::vision {

// What the bytes mean. A mask is a byte per pixel and would be 4x larger as
// float32 (and 3x larger still as base64 text), so the transport carries the
// element type instead of assuming floats.
enum class TensorKind : std::uint8_t {
  Float32 = 0,
  Uint8 = 1,
};

// A tensor a stage produced, in the shape it crosses to JS.
//
// `rows × dims` elements in row-major order: `values` when the kind is Float32,
// `bytes` when it is Uint8. It exists because the frame context is a JSON value
// domain: a 512-float embedding written there costs ~10 kB of text plus 512
// boxed numbers, and a 350 kB mask would cost megabytes.
struct TensorBlob {
  std::string key;
  std::uint32_t rows = 0;
  std::uint32_t dims = 0;
  TensorKind kind = TensorKind::Float32;
  std::vector<float> values;
  std::vector<std::uint8_t> bytes;

  // Bytes per element: 1 for Uint8, 4 for Float32.
  std::uint32_t elementSize() const { return kind == TensorKind::Uint8 ? 1u : 4u; }
};

// Collects the tensors one frame produced. The pipeline owns one per frame and
// hands it to every stage; a stage writes into it and must not retain it — the
// same lifetime rule as `context`.
//
// A stage that needs no tensor ignores it. `TensorBlob::values` is already a
// copy of the model output, so nothing here touches the frame buffer or the
// lease: by the time the sink is drained, the caller's `FrameAccess` may be gone.
class IPayloadSink {
 public:
  virtual ~IPayloadSink() = default;
  virtual void write(TensorBlob blob) = 0;
};

// One link in a native pipeline. The Camera owns the loop; a stage owns one
// model task and nothing else: it reads the frame it was handed, writes its
// result into the frame-level context, and returns.
//
// `context` is the same map for every stage of one frame and is never shared
// between frames. A stage may read keys written by earlier stages and must not
// assume keys it did not write are present. It is a Nitro `AnyMap` rather than a
// new container on purpose: the same value domain already crosses the boundary
// in both directions, so a result a stage writes is the object JS receives.
//
// `run` is synchronous and must not retain `image`: the pixels belong to the
// caller's lease and die with it. A stage that wants to run work elsewhere must
// take ownership first. That is a contract requirement — the type system does
// not enforce it, and hiding a pointer behind a proxy type would only move the
// same promise somewhere less obvious.
//
// The context is declared as an opaque `AnyMap` here instead of including
// Nitro's header: vision stays a pure C++ pixel library, and only the files that
// actually read or write context values pull Nitro in.
class NITRO_ONNX_VISION_API IPipelineStage {
 public:
  virtual ~IPipelineStage() = default;

  // `sink` is optional: a caller that only wants the JSON context passes
  // `nullptr`, and stages that produce tensors then report `InvalidArgument`
  // rather than quietly writing a number array into the context.
  virtual core::NativeStatus run(const std::shared_ptr<NativeImage>& image,
                                 const std::shared_ptr<margelo::nitro::AnyMap>& context,
                                 IPayloadSink* sink = nullptr) = 0;
};

// Handles are what cross the package boundary. The Camera spec cannot name
// Vision's hybrid types (each package gets its own generated prototypes, and a
// cross-package reference fails that check), so it carries a number and Vision
// resolves it back to a stage.
//
// The registry keeps weak references only: a handle dies with the object that
// produced it, which is what stops a stage from outliving its session. A caller
// that needs the stage across a frame retains the shared_ptr once, at assembly
// time, and holds it for as long as that pipeline snapshot is installed.
//
// Returns 0 for a null stage; every resolving call returns null for 0, for an
// unknown handle, or for one whose object is already gone.
NITRO_ONNX_VISION_API std::uint64_t stageHandleOf(const std::shared_ptr<IPipelineStage>& stage);
NITRO_ONNX_VISION_API std::shared_ptr<IPipelineStage> resolveStage(std::uint64_t handle);
NITRO_ONNX_VISION_API void releaseStage(std::uint64_t handle);
// Entries that still resolve, after pruning the dead ones. For tests and for a
// leak check after a pipeline is torn down.
NITRO_ONNX_VISION_API std::size_t liveStageCount();

}  // namespace nitro_onnx::vision
