// ------------------------------------------------------------------------------
// The pipeline runner, over real pixels but fake stages: what has to hold is the
// frame contract (one fresh map per frame, static context copied not shared,
// failures located by index) and the result shape (declared outputs only, JSON
// for the platform leg).
// ------------------------------------------------------------------------------
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <variant>
#include <vector>

#include <NitroModules/AnyMap.hpp>

#include "nitro_onnx/vision/image_buffer.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"
#include "nitro_onnx/vision_camera/pipeline_frame.hpp"
#include "nitro_onnx/vision_camera/pipeline_json.hpp"
#include "nitro_onnx/vision_camera/pipeline_runner.hpp"
#include "nitro_onnx/vision_camera/run_cancellation.hpp"

using namespace nitro_onnx;
using namespace nitro_onnx::vision_camera;
namespace vc = nitro_onnx::vision_camera;
// The one tensor key these tests look for in a frame's key table.
const std::string kEmbeddingKey = "embedding";

using margelo::nitro::AnyArray;
using margelo::nitro::AnyMap;

namespace {

int failures = 0;

void check(bool condition, const std::string& label) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", label.c_str());
  }
}

class NoopRelease final : public vision::FrameRelease {
 public:
  void release() noexcept override {}
};

struct Harness {
  std::shared_ptr<vision::ImageBuffer> buffer;

  Harness() { buffer = std::make_shared<vision::ImageBuffer>(
                  vision::ImageBuffer::alloc(64, 48, vision::PixelFormat::RGB888)); }

  vision::FrameAccess access() const {
    vision::FrameMetadata metadata;
    metadata.width = buffer->view().width;
    metadata.height = buffer->view().height;
    metadata.format = buffer->view().format;
    metadata.timestampNs = 1;
    metadata.sequence = 2;
    return vision::FrameAccess(buffer->view(), metadata, std::make_unique<NoopRelease>());
  }
};

// Writes a box-shaped array, like a detector would.
class DetectorLikeStage final : public vision::IPipelineStage {
 public:
  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>& image,
                         const std::shared_ptr<AnyMap>& context, vision::IPayloadSink* /*sink*/) override {
    ++calls;
    AnyArray boxes;
    margelo::nitro::AnyObject box;
    box.emplace("classId", margelo::nitro::AnyValue{static_cast<std::int64_t>(0)});
    box.emplace("score", margelo::nitro::AnyValue{0.5});
    box.emplace("x0", margelo::nitro::AnyValue{static_cast<double>(image->view().width) / 2.0});
    boxes.emplace_back(margelo::nitro::AnyValue{std::move(box)});
    context->setArray("detections", boxes);
    return std::monostate{};
  }

  int calls = 0;
};

// Reads what the detector wrote and appends to a static array, which is the
// cheap way to prove the assembled context was copied, not shared.
class ReaderStage final : public vision::IPipelineStage {
 public:
  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>&,
                         const std::shared_ptr<AnyMap>& context, vision::IPayloadSink* /*sink*/) override {
    ++calls;
    const std::size_t boxes = context->isArray("detections") ? context->getArray("detections").size() : 0;
    context->setString("text", boxes == 0 ? "none" : "one");
    if (context->isArray("tags")) {
      AnyArray tags = context->getArray("tags");
      tags.emplace_back(margelo::nitro::AnyValue{static_cast<double>(calls)});
      context->setArray("tags", tags);
    }
    return std::monostate{};
  }

  int calls = 0;
};

// Records the run generation the frame was bound to, the value a JS stage
// compares against the live counter to decide it was cancelled.
class GenerationStage final : public vision::IPipelineStage {
 public:
  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>&,
                         const std::shared_ptr<AnyMap>&, vision::IPayloadSink*) override {
    seen = vc::currentRunGeneration();
    return std::monostate{};
  }

  std::uint64_t seen = 0;
};

class FailingStage final : public vision::IPipelineStage {
 public:
  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>&,
                         const std::shared_ptr<AnyMap>&, vision::IPayloadSink*) override {
    return core::NativeError{core::Error::Code::InvalidArgument, "stage refused the frame"};
  }
};

// Writes nothing into the context, only a tensor: the case that has to work
// without any key to hang it on.
class EmbeddingStage final : public vision::IPipelineStage {
 public:
  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>&,
                         const std::shared_ptr<AnyMap>&, vision::IPayloadSink* sink) override {
    if (sink == nullptr) {
      return core::NativeError{core::Error::Code::InvalidArgument, "no sink"};
    }
    vision::TensorBlob blob;
    blob.key = "embedding";
    blob.rows = 1;
    blob.dims = 3;
    blob.values = {0.5f, -1.5f, 2.5f};
    sink->write(std::move(blob));
    return std::monostate{};
  }
};

std::shared_ptr<AnyMap> params(std::vector<std::string> outputs) {
  auto map = AnyMap::make(outputs.size() + 1);
  AnyArray list;
  for (auto& name : outputs) {
    list.emplace_back(margelo::nitro::AnyValue{name});
  }
  map->setArray("outputs", list);
  return map;
}

}  // namespace

int main() {
  Harness harness;

  // ---- tensors: carried by default, filtered by `outputs` ------------------
  {
    auto stage = std::make_shared<EmbeddingStage>();

    // No declaration: everything a stage produced travels back, bytes included.
    auto snapshot = PipelineSnapshot::assemble(
        {PipelineEntry{vision::stageHandleOf(stage), AnyMap::make()}});
    const PipelineOutcome outcome = PipelineRunner(snapshot).run(harness.access());
    check(outcome.status == PipelineStatus::Completed, "payload-only stage completes");
    check(outcome.payloads.size() == 1, "one payload comes back");
    check(outcome.payloads[0].key == "embedding" && outcome.payloads[0].dims == 3,
          "the payload keeps its key and shape");
    check(outcome.payloads[0].values[1] == -1.5f, "values survive the frame");
    // The frame names the tensor in its key table; the values are a section, so
    // a consumer can skip them without paying for a decode.
    const auto frame = pipelineFrameBinary(outcome, 1, 2);
    check(std::search(frame.begin(), frame.end(), kEmbeddingKey.begin(), kEmbeddingKey.end()) !=
              frame.end(),
          "the frame names the payload in its key table");
  }
  {
    auto stage = std::make_shared<EmbeddingStage>();
    // Declared outputs that do not mention the tensor: it stays inside, same
    // rule the context keys follow.
    auto snapshot = PipelineSnapshot::assemble(
        {PipelineEntry{vision::stageHandleOf(stage), params({"detections"})}});
    const PipelineOutcome outcome = PipelineRunner(snapshot).run(harness.access());
    check(outcome.payloads.empty(), "an undeclared tensor is filtered out");
    const auto emptyFrame = pipelineFrameBinary(outcome, 1, 2);
    check(std::search(emptyFrame.begin(), emptyFrame.end(), kEmbeddingKey.begin(),
                      kEmbeddingKey.end()) == emptyFrame.end(),
          "a filtered tensor leaves no key behind");
  }

  // ---- a two-stage chain ---------------------------------------------------
  {
    auto detector = std::make_shared<DetectorLikeStage>();
    auto reader = std::make_shared<ReaderStage>();
    auto context = params({"text", "tags"});
    context->setInt64("threshold", 40);
    AnyArray seed;
    seed.emplace_back(margelo::nitro::AnyValue{0.0});
    context->setArray("tags", seed);

    auto snapshot = PipelineSnapshot::assemble({
        PipelineEntry{vision::stageHandleOf(detector), context},
        PipelineEntry{vision::stageHandleOf(reader), params({"text"})},
    });
    check(snapshot->size() == 2, "both handles resolved");
    check(snapshot->missingIndex() < 0, "nothing missing");
    check(snapshot->runnable(), "snapshot is runnable");

    const PipelineRunner runner(snapshot);
    const PipelineOutcome outcome = runner.run(harness.access());
    check(outcome.status == PipelineStatus::Completed, "the chain completes");
    check(outcome.stageIndex == -1, "a completed frame did not stop anywhere");
    check(outcome.stageCount == 2, "stage count reported");
    check(outcome.elapsedNs > 0, "elapsed is measured");
    check(outcome.context != nullptr, "a result map comes back");

    // Only the declared key travels; `detections` and `threshold` stayed inside.
    check(outcome.context->contains("text"), "declared output is present");
    check(outcome.context->getString("text") == "one", "the reader saw the detector's boxes");
    check(!outcome.context->contains("detections"), "an undeclared key is filtered out");
    check(!outcome.context->contains("threshold"), "static parameters are not echoed back");

    const std::string json = pipelineJson(outcome.context);
    check(json.find("\"text\":\"one\"") != std::string::npos, "JSON carries the string value");

    // ---- frames do not leak into each other ------------------------------
    const PipelineOutcome second = runner.run(harness.access());
    check(second.status == PipelineStatus::Completed, "a second frame completes");
    check(second.context->getString("text") == "one", "the second frame sees its own boxes");

    // The static `tags` array was copied per frame: two frames appended twice
    // each to *their own* array, so the assembled one is still one element long.
    const AnyArray assembled = context->getArray("tags");
    check(assembled.size() == 1, "the assembled context keeps its original array");
    check(detector->calls == 2 && reader->calls == 2, "each stage ran once per frame");
  }

  // ---- a failing stage is located -----------------------------------------
  {
    auto detector = std::make_shared<DetectorLikeStage>();
    auto failing = std::make_shared<FailingStage>();
    auto snapshot = PipelineSnapshot::assemble(
        {PipelineEntry{vision::stageHandleOf(detector), params({})},
         PipelineEntry{vision::stageHandleOf(failing), params({})}});
    const PipelineRunner runner(snapshot);
    const PipelineOutcome outcome = runner.run(harness.access());
    check(outcome.status == PipelineStatus::StageFailed, "failure is reported");
    check(outcome.stageIndex == 1, "the failing index is the second stage");
    check(outcome.errorCode == static_cast<std::int32_t>(core::Error::Code::InvalidArgument),
          "the error code travels");
    check(outcome.message == "stage refused the frame", "the message travels");
    check(outcome.context == nullptr, "a failed frame returns no partial result");
    check(detector->calls == 1, "the first stage ran, the failing one ended the chain");
  }

  // ---- a handle that does not resolve --------------------------------------
  {
    std::uint64_t dead = 0;
    {
      auto stage = std::make_shared<DetectorLikeStage>();
      dead = vision::stageHandleOf(stage);
    }
    auto snapshot = PipelineSnapshot::assemble({PipelineEntry{dead, params({})}});
    check(snapshot->missingIndex() == 0, "a dead handle is reported at assembly");
    check(!snapshot->runnable(), "a snapshot with a dead handle is not runnable");
    check(snapshot->size() == 0, "the dead stage is not kept");

    const PipelineRunner runner(snapshot);
    const PipelineOutcome outcome = runner.run(harness.access());
    check(outcome.status == PipelineStatus::StageMissing, "the frame fails whole");
    check(outcome.stageIndex == 0, "the missing index travels");
  }

  // ---- degenerates ---------------------------------------------------------
  {
    auto empty = PipelineSnapshot::assemble({});
    check(!empty->runnable(), "an empty snapshot is not runnable");
    const PipelineOutcome outcome = PipelineRunner(empty).run(harness.access());
    check(outcome.status == PipelineStatus::NoPipeline, "no pipeline is its own status");
    check(outcome.stageCount == 0, "stage count is zero");
  }
  {
    auto stage = std::make_shared<DetectorLikeStage>();
    auto snapshot = PipelineSnapshot::assemble({PipelineEntry{vision::stageHandleOf(stage), params({})}});
    const PipelineOutcome outcome = PipelineRunner(snapshot).run(vision::FrameAccess{});
    check(outcome.status == PipelineStatus::FrameUnavailable, "an empty access is refused");
    check(stage->calls == 0, "no stage ran on an unavailable frame");
  }

  // ---- JSON shape ----------------------------------------------------------
  {
    auto map = AnyMap::make();
    map->setNull("nothing");
    map->setBoolean("flag", true);
    map->setInt64("count", 7);
    map->setString("quoted", "a\"b\\c\nd");
    margelo::nitro::AnyObject nested;
    nested.emplace("x", margelo::nitro::AnyValue{1.5});
    map->setObject("point", nested);
    map->setDouble("nan", std::nan(""));

    const std::string json = pipelineJson(map);
    check(json.find("\"nothing\":null") != std::string::npos, "null survives");
    check(json.find("\"flag\":true") != std::string::npos, "bool survives");
    check(json.find("\"count\":7") != std::string::npos, "int64 prints without a decimal point");
    check(json.find("\"quoted\":\"a\\\"b\\\\c\\nd\"") != std::string::npos, "quotes and escapes are escaped");
    check(json.find("\"point\":{\"x\":1.5}") != std::string::npos, "nested object survives");
    check(json.find("\"nan\":null") != std::string::npos, "NaN degrades to null instead of invalid JSON");
  }

  // ---- a stop between the take and the run --------------------------------
  {
    auto stage = std::make_shared<GenerationStage>();
    auto cancellation = std::make_shared<vc::RunCancellation>();
    auto snapshot = PipelineSnapshot::assemble(
        {PipelineEntry{vision::stageHandleOf(stage), AnyMap::make()}});
    const vc::PipelineRunner runner(snapshot, cancellation);

    // The take already happened when the camera stopped: the frame keeps the
    // generation it was taken under instead of the one the stop left behind.
    const std::uint64_t captured = vc::RunGuard::captureGeneration(cancellation.get());
    cancellation->cancel();
    runner.run(harness.access(), captured);
    check(stage->seen == captured, "a stop after the take is still visible to the frame");

    // Without an explicit value the runner reads the live counter, which is the
    // post-stop one - the reason the bridges pass the value in.
    runner.run(harness.access());
    check(stage->seen == cancellation->generation(), "a fresh run reads the live counter");
  }

  if (failures == 0) {
    std::printf("pipeline runner: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "pipeline runner: %d failures\n", failures);
  return 1;
}
