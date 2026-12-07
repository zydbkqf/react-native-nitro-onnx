#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "nitro_onnx/vision/frame_source.hpp"
#include "nitro_onnx/vision_camera/run_cancellation.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"
#include "nitro_onnx/vision_camera/export.hpp"

namespace margelo::nitro {
class AnyMap;
}

namespace nitro_onnx::vision_camera {

// One installed stage. The context is the static parameter snapshot JS handed
// in at setPipeline: every frame starts from a copy of it, so a frame can never
// carry a value into the next one.
struct NITRO_ONNX_VISION_CAMERA_API PipelineEntry {
  std::uint64_t stageHandle = 0;
  std::shared_ptr<margelo::nitro::AnyMap> context;
};

enum class PipelineStatus : std::uint8_t {
  Completed = 0,
  /** Nothing installed: the frame is refused, never handed to the processor. */
  NoPipeline = 1,
  /** A handle did not resolve. Reported at assembly for a whole pipeline, or per
   *  frame for one that was released while installed. */
  StageMissing = 2,
  StageFailed = 3,
  /** The frame's own access was expired or empty before the first stage ran. */
  FrameUnavailable = 4,
};

// One tensor the frame produced, ready to cross to JS as bytes.
//
// `rows × dims` elements, row-major: floats for an embedding, bytes for a mask.
// It is the runner's copy of the stage's `TensorBlob`, so nothing here points
// into the frame buffer: the lease may be released before JS touches these
// values.
struct NITRO_ONNX_VISION_CAMERA_API PipelinePayload {
  std::string key;
  std::uint32_t rows = 0;
  std::uint32_t dims = 0;
  vision::TensorKind kind = vision::TensorKind::Float32;
  std::vector<float> values;
  std::vector<std::uint8_t> bytes;
};

struct NITRO_ONNX_VISION_CAMERA_API PipelineOutcome {
  PipelineStatus status = PipelineStatus::NoPipeline;
  /** 0-based index of the stage that failed, or of the missing handle. Stays
   *  `-1` on success: a completed frame did not stop anywhere. */
  std::int32_t stageIndex = -1;
  std::uint32_t stageCount = 0;
  /** core::Error::Code when status is StageFailed; serialized by name, not by value. */
  std::int32_t errorCode = 0;
  std::string message;
  std::uint64_t elapsedNs = 0;
  /** The filtered result map: only keys a stage declared as outputs. */
  std::shared_ptr<margelo::nitro::AnyMap> context;
  /** The full frame context, kept for the native overlay only. `outputs` decides
   *  what leaves for JS; whether the preview can draw must not depend on it. */
  std::shared_ptr<margelo::nitro::AnyMap> overlayContext;
  /** The filtered tensors: same rule as `context`, by key. Empty is normal. */
  std::vector<PipelinePayload> payloads;
};

// Immutable picture of what a frame runs.
//
// Assembly resolves every handle once and keeps the stages alive for as long as
// this snapshot is installed — that is the whole point of `retain`: the JS
// object may be collected, the pipeline keeps working until it is replaced. A
// handle that does not resolve is recorded here, so `setPipeline` can report it
// immediately instead of failing the first frame.
class NITRO_ONNX_VISION_CAMERA_API PipelineSnapshot {
 public:
  static std::shared_ptr<PipelineSnapshot> assemble(std::vector<PipelineEntry> entries);

  std::size_t size() const;
  // 0-based index of the first handle that failed to resolve, or -1.
  std::int32_t missingIndex() const;
  // True when the snapshot has at least one runnable stage.
  bool runnable() const;

 private:
  friend class PipelineRunner;

  struct Stage {
    std::shared_ptr<vision::IPipelineStage> stage;
    std::shared_ptr<margelo::nitro::AnyMap> context;
  };

  std::vector<Stage> stages_;
  // Declared once, at assembly: reading `outputs` per frame would delete the
  // declaration on the first frame and silently return empty results after it.
  std::vector<std::string> outputs_;
  std::int32_t missingIndex_ = -1;
};

// Runs one frame through one snapshot.
//
// Not thread-safe and not meant to be: the camera executes at most one frame at
// a time, and making that a property of this class would hide a scheduling bug
// behind a mutex instead of exposing it.
class NITRO_ONNX_VISION_CAMERA_API PipelineRunner {
 public:
  // `cancellation` is the camera's own generation, bound for the frame so a JS
  // stage can tell a stop of this camera from a stop of another one. Null keeps
  // the frame uncancellable, which is what a host test wants.
  explicit PipelineRunner(std::shared_ptr<PipelineSnapshot> snapshot,
                          std::shared_ptr<RunCancellation> cancellation = nullptr);

  // Takes the access by value: the pixels outlive this call only until the
  // stages are done, and the guard is what keeps them alive in between.
  PipelineOutcome run(vision::FrameAccess access) const;

  // `startGeneration` must be read from the cancellation before the frame is
  // taken: a stop() between the take and the first stage has to cancel the
  // frame, and re-reading the counter here would hide it.
  PipelineOutcome run(vision::FrameAccess access, std::uint64_t startGeneration) const;

  const PipelineSnapshot& snapshot() const;

 private:
  std::shared_ptr<PipelineSnapshot> snapshot_;
  std::shared_ptr<RunCancellation> cancellation_;
};

}  // namespace nitro_onnx::vision_camera
