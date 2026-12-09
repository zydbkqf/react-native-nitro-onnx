#include "nitro_onnx/vision_camera/pipeline_runner.hpp"

#include "nitro_onnx/vision_camera/js_stage.hpp"
#include "nitro_onnx/vision_camera/run_cancellation.hpp"

#include <chrono>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include <NitroModules/AnyMap.hpp>

namespace nitro_onnx::vision_camera {

namespace {

namespace vc = nitro_onnx::vision;

// Clockwise degrees the consumer must apply to make the buffer upright, which is
// what CameraX's `rotationDegrees` and EXIF both mean.
constexpr std::string_view kFrameRotation = "frameRotation";

// The same key the OCR and face stages read. Only the producer can fill it: the
// capture stack knows which matrix its planes were built with, and no stage can
// recover that from the samples alone.
constexpr std::string_view kColorMatrix = "colorMatrix";

std::int64_t rotationDegreesOf(vc::FrameOrientation orientation) {
  switch (orientation) {
    case vc::FrameOrientation::Rotate90: return 90;
    case vc::FrameOrientation::Rotate180: return 180;
    case vc::FrameOrientation::Rotate270: return 270;
    default: return 0;
  }
}

std::uint64_t nowNs() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// `outputs` is a declaration, not data: it leaves the static context before the
// copy is merged into a frame, so no stage sees a key nobody wrote for it.
std::vector<std::string> takeOutputKeys(const std::shared_ptr<margelo::nitro::AnyMap>& context) {
  std::vector<std::string> keys;
  if (context == nullptr || !context->isArray("outputs")) {
    return keys;
  }
  const auto value = context->getAny("outputs");
  if (const auto* list = std::get_if<margelo::nitro::AnyArray>(&value); list != nullptr) {
    keys.reserve(list->size());
    for (const auto& item : *list) {
      if (const auto* text = std::get_if<std::string>(&item); text != nullptr && !text->empty()) {
        keys.push_back(*text);
      }
    }
  }
  context->remove("outputs");
  return keys;
}

// The per-frame collector. One instance per `run`, handed to every stage; it
// outlives the stage calls and not the frame.
class CollectedPayloads final : public vc::IPayloadSink {
 public:
  void write(vc::TensorBlob blob) override {
    payloads.push_back(PipelinePayload{std::move(blob.key), blob.rows, blob.dims, blob.kind,
                                       std::move(blob.values), std::move(blob.bytes)});
  }

  std::vector<PipelinePayload> payloads;
};

}  // namespace

std::shared_ptr<PipelineSnapshot> PipelineSnapshot::assemble(std::vector<PipelineEntry> entries) {
  auto snapshot = std::make_shared<PipelineSnapshot>();
  snapshot->stages_.reserve(entries.size());
  for (auto& entry : entries) {
    auto stage = vc::resolveStage(entry.stageHandle);
    if (stage == nullptr && entry.stageHandle >= kJsStageHandleBase) {
      // A JS function stage lives in this package's own registry: vision only
      // knows native stages, and the handle range keeps the two apart.
      stage = resolveJsStage(entry.stageHandle);
    }
    if (stage == nullptr) {
      if (snapshot->missingIndex_ < 0) {
        snapshot->missingIndex_ = static_cast<std::int32_t>(snapshot->stages_.size());
      }
    } else {
      for (const auto& key : takeOutputKeys(entry.context)) {
        snapshot->outputs_.push_back(key);
      }
      snapshot->stages_.push_back(Stage{std::move(stage), std::move(entry.context)});
    }
  }
  return snapshot;
}

std::size_t PipelineSnapshot::size() const { return stages_.size(); }

std::int32_t PipelineSnapshot::missingIndex() const { return missingIndex_; }

bool PipelineSnapshot::runnable() const { return !stages_.empty() && missingIndex_ < 0; }

PipelineRunner::PipelineRunner(std::shared_ptr<PipelineSnapshot> snapshot,
                               std::shared_ptr<RunCancellation> cancellation)
    : snapshot_(std::move(snapshot)), cancellation_(std::move(cancellation)) {}

const PipelineSnapshot& PipelineRunner::snapshot() const { return *snapshot_; }

PipelineOutcome PipelineRunner::run(vc::FrameAccess access) const {
  return run(std::move(access), RunGuard::captureGeneration(cancellation_.get()));
}

PipelineOutcome PipelineRunner::run(vc::FrameAccess access, std::uint64_t startGeneration) const {
  PipelineOutcome outcome;
  if (snapshot_ != nullptr && snapshot_->missingIndex_ >= 0) {
    // A handle released while the pipeline was installed. The frame still fails
    // whole: running a suffix of the chain would produce a result that looks
    // complete and is not. Checked before the empty case so a dead-only pipeline
    // reports *why* it is not runnable.
    outcome.stageCount = static_cast<std::uint32_t>(snapshot_->stages_.size());
    outcome.status = PipelineStatus::StageMissing;
    outcome.stageIndex = static_cast<std::int32_t>(snapshot_->missingIndex_);
    return outcome;
  }
  if (snapshot_ == nullptr || snapshot_->stages_.empty()) {
    outcome.status = PipelineStatus::NoPipeline;
    return outcome;
  }
  outcome.stageCount = static_cast<std::uint32_t>(snapshot_->stages_.size());
  if (!access.valid()) {
    outcome.status = PipelineStatus::FrameUnavailable;
    return outcome;
  }

  // Per frame: one fresh map, seeded from each entry's static snapshot. Values
  // are copied by `merge`, so a nested array a stage appends to is this frame's
  // own array, never the assembled one.
  auto frame = margelo::nitro::AnyMap::make();
  for (auto& stage : snapshot_->stages_) {
    frame->merge(stage.context);
  }

  // The access guard is handed to the image as its owner: the pixels stay
  // readable exactly as long as the image does, and both die at the end of this
  // call. An async stage would have to copy its input — that is the contract.
  auto owner = std::make_shared<vc::FrameAccess>(std::move(access));
  // The frame's own orientation rides along: geometry a stage derives from pixels
  // (an OCR line that runs vertically in a 90°-turned buffer) cannot be read
  // correctly without it, and the metadata is the only place that knows.
  frame->setInt64(std::string(kFrameRotation), rotationDegreesOf(owner->metadata().orientation));
  // Declared by the capture adapter, never inferred here: a camera that knows it
  // emits 8-bit BT.601 limited range says so once, and the stages that have to
  // convert chroma read it like any other context key. An entry in the pipeline
  // context still wins, because the merge above ran first.
  if (const auto& yuv = owner->metadata().yuv; yuv.has_value()) {
    margelo::nitro::AnyObject matrix;
    matrix.emplace("space", yuv->space == vc::ColorSpace::BT601 ? "bt601" : "bt709");
    matrix.emplace("range", yuv->range == vc::ColorRange::Limited ? "limited" : "full");
    frame->setObject(std::string(kColorMatrix), matrix);
  }
  const auto image = vc::nativeImage(owner->view(), owner, vc::PixelHosting::Native);
  if (image == nullptr) {
    outcome.status = PipelineStatus::FrameUnavailable;
    return outcome;
  }

  // Bound for the rest of the frame: a stage that waits on JS reads this camera's
  // generation, so another camera's stop() cannot cancel this frame.
  RunGuard guard(cancellation_.get(), startGeneration);
  CollectedPayloads sink;
  const std::uint64_t started = nowNs();
  for (std::size_t index = 0; index < snapshot_->stages_.size(); ++index) {
    const core::NativeStatus status = snapshot_->stages_[index].stage->run(image, frame, &sink);
    if (const auto* error = std::get_if<core::NativeError>(&status); error != nullptr) {
      outcome.status = PipelineStatus::StageFailed;
      outcome.stageIndex = static_cast<std::int32_t>(index);
      outcome.errorCode = static_cast<std::int32_t>(error->code);
      outcome.message = error->message;
      outcome.elapsedNs = nowNs() - started;
      return outcome;
    }
  }
  outcome.elapsedNs = nowNs() - started;
  outcome.status = PipelineStatus::Completed;

  // The overlay reads the whole frame: a pipeline that only exports `embedding`
  // still has detections to draw, and filtering them away for JS must not empty
  // the preview.
  outcome.overlayContext = frame;

  // Only declared keys travel back. Everything else stayed between stages.
  auto result = margelo::nitro::AnyMap::make(snapshot_->outputs_.size());
  for (const auto& key : snapshot_->outputs_) {
    if (frame->contains(key)) {
      result->setAny(key, frame->getAny(key));
    }
  }
  outcome.context = std::move(result);

  // Same declaration rule as the context keys: `outputs` is a list of what
  // travels back, and it does not matter whether the value is text or bytes.
  if (snapshot_->outputs_.empty()) {
    outcome.payloads = std::move(sink.payloads);
  } else {
    for (auto& payload : sink.payloads) {
      for (const auto& key : snapshot_->outputs_) {
        if (payload.key == key) {
          outcome.payloads.push_back(std::move(payload));
          break;
        }
      }
    }
  }
  return outcome;
}

}  // namespace nitro_onnx::vision_camera
