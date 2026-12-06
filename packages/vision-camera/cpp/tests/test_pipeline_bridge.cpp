// ------------------------------------------------------------------------------
// The platform bridge's pure-C++ half: the JSON leg (parse on the way in,
// serialize on the way out) and the handle's result slot. No JNI, no Kotlin — what
// is checked here is the part that would otherwise only be tested by a phone.
// ------------------------------------------------------------------------------
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <NitroModules/AnyMap.hpp>

#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"
#include "nitro_onnx/vision_camera/pipeline_json.hpp"
#include "nitro_onnx/vision_camera/pipeline_runner.hpp"
#include "../bridge/SchedulerHandle.hpp"

using namespace nitro_onnx;
using namespace nitro_onnx::vision_camera;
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

class NoopStage final : public vision::IPipelineStage {
 public:
  core::NativeStatus run(const std::shared_ptr<vision::NativeImage>&,
                         const std::shared_ptr<AnyMap>&, vision::IPayloadSink*) override {
    return core::NativeStatus{};
  }
};

// --- JSON in ----------------------------------------------------------------

void testParseBasics() {
  // Piece by piece first: a failure here names the shape that broke, instead of
  // only saying the whole document did.
  const auto fraction = parsePipelineContext(R"({"scoreThreshold":0.35})");
  const auto integer = parsePipelineContext(R"({"maxDetections":20})");
  const auto list = parsePipelineContext(R"({"labels":["a","b"]})");
  const auto nested = parsePipelineContext(R"({"nested":{"on":true}})");
  const auto nullValue = parsePipelineContext(R"({"missing":null})");
  check(fraction != nullptr, "fraction object parses");
  check(integer != nullptr, "integer object parses");
  check(list != nullptr, "array object parses");
  check(nested != nullptr, "nested object parses");
  check(nullValue != nullptr, "null value parses");

  auto map = parsePipelineContext(
      R"({"scoreThreshold":0.35,"maxDetections":20,"labels":["a","b"],"nested":{"on":true},)"
      R"("missing":null})");
  check(map != nullptr, "parse returns a map");
  if (map == nullptr) return;

  check(map->isDouble("scoreThreshold"), "fraction stays a double");
  check(map->getDouble("scoreThreshold") == 0.35, "fraction value");
  check(map->isInt64("maxDetections"), "integer stays int64");
  check(map->getInt64("maxDetections") == 20, "integer value");
  check(map->isArray("labels"), "array stays an array");
  check(map->getArray("labels").size() == 2, "array length");
  check(std::get<std::string>(map->getArray("labels")[0]) == "a", "array element");
  check(map->isObject("nested"), "nested object stays an object");
  check(map->getObject("nested").at("on") == margelo::nitro::AnyValue(true), "nested flag");
  check(map->isNull("missing"), "explicit null survives");
}

void testParseEdges() {
  check(parsePipelineContext("") == nullptr, "empty text is refused");
  check(parsePipelineContext("[]") == nullptr, "a top-level array is refused");
  check(parsePipelineContext(R"({"a":})") == nullptr, "missing value is refused");
  check(parsePipelineContext(R"({"a":1}) trailing") == nullptr, "trailing text is refused");
  check(parsePipelineContext(R"({"a":"\q"})") == nullptr, "bad escape is refused");
  check(parsePipelineContext(R"({"a":1,})") == nullptr, "trailing comma is refused");

  // Depth cap: a shallow context still parses, a document deeper than the limit
  // is refused instead of recursing until the stack runs out.
  std::string shallow = R"({"a":)";
  for (int i = 0; i < 8; ++i) shallow += R"({"b":)";
  shallow += "1";
  for (int i = 0; i <= 8; ++i) shallow += "}";
  check(parsePipelineContext(shallow) != nullptr, "a shallow nested context parses");

  std::string deep = R"({"a":)";
  for (int i = 0; i < 64; ++i) deep += R"({"b":)";
  deep += "1";
  for (int i = 0; i <= 64; ++i) deep += "}";
  check(parsePipelineContext(deep) == nullptr, "a document past the depth cap is refused");

  auto big = parsePipelineContext(R"({"n":9007199254740993})");
  check(big != nullptr && big->isInt64("n"), "an integer past 2^53 stays an integer");
  if (big != nullptr) check(big->getInt64("n") == 9007199254740993LL, "int64 magnitude kept");

  auto overflow = parsePipelineContext(R"({"n":123456789012345678901234567890})");
  check(overflow != nullptr && overflow->isDouble("n"), "an int64 overflow falls back to double");

  // JSON carries astral characters as surrogate pairs; the map must hold one
  // code point per character, or the text arrives split in two.
  auto emoji = parsePipelineContext(R"({"t":"\ud83d\ude00"})");
  check(emoji != nullptr && emoji->isString("t"), "surrogate pair parsed");
  if (emoji != nullptr) check(emoji->getString("t") == "\xF0\x9F\x98\x80", "surrogate pair combined");
}

void testParseRoundTrip() {
  auto source = parsePipelineContext(R"({"a":1,"b":2.5,"c":"x","d":[1,true,null]})");
  check(source != nullptr, "round-trip source parsed");
  if (source == nullptr) return;
  const std::string text = pipelineJson(source);
  auto back = parsePipelineContext(text);
  check(back != nullptr, "round-trip text parsed");
  if (back == nullptr) return;
  check(back->isInt64("a") && back->getInt64("a") == 1, "int survives the round trip");
  check(back->isDouble("b") && back->getDouble("b") == 2.5, "double survives the round trip");
  check(back->getArray("d").size() == 3, "array survives the round trip");
}

// --- Result out -------------------------------------------------------------

void testResultJson() {
  PipelineOutcome outcome;
  outcome.status = PipelineStatus::Completed;
  outcome.stageCount = 2;
  outcome.elapsedNs = 1234;
  outcome.context = AnyMap::make();
  outcome.context->setString("text", "hello");
  outcome.context->setDouble("score", 0.5);

  const std::string completed = pipelineResultJson(outcome, 7, 99);
  check(completed.find("\"status\":\"completed\"") != std::string::npos, "status is text");
  check(completed.find("\"sequence\":7") != std::string::npos, "sequence is carried");
  check(completed.find("\"timestampNs\":99") != std::string::npos, "timestamp is carried");
  check(completed.find("\"error\"") == std::string::npos, "no error key when completed");
  check(completed.find("\"stageIndex\":-1") != std::string::npos,
        "completed frame reports stageIndex -1, not 2^64-1");
  check(completed.find("\"text\":\"hello\"") != std::string::npos, "context key present");
  check(completed.find("\"overlay\":[]") != std::string::npos,
        "no tasks means no overlay primitives");

  // A detection becomes one rect in source pixels; the view scales it, so the
  // numbers here must not be normalized.
  PipelineOutcome drawn;
  drawn.status = PipelineStatus::Completed;
  drawn.context = parsePipelineContext(
      R"({"imageWidth":640,"imageHeight":480,"detections":[{"classId":0,"score":0.9,"x0":10,"y0":20,"x1":100,"y1":200}]})");
  const std::string drawnText = pipelineResultJson(drawn, 9, 101);
  check(drawnText.find("\"kind\":\"rect\"") != std::string::npos, "a detection is drawn as a rect");
  check(drawnText.find("\"points\":[10,20,100,200]") != std::string::npos,
        "rect keeps the detection's pixels");
  check(drawnText.find("\"classId\":0") != std::string::npos, "class id travels with the rect");

  // `outputs` only decides what leaves native. Drawing must keep working when
  // the caller asked for the embedding alone, so overlay reads overlayContext.
  PipelineOutcome filtered;
  filtered.status = PipelineStatus::Completed;
  filtered.context = parsePipelineContext(R"({"embedding":[0.5,0.25]})");
  filtered.overlayContext = parsePipelineContext(
      R"({"imageWidth":640,"imageHeight":480,"detections":[{"classId":0,"score":0.9,"x0":10,"y0":20,"x1":100,"y1":200}]})");
  const std::string filteredText = pipelineResultJson(filtered, 10, 102);
  check(filteredText.find("\"kind\":\"rect\"") != std::string::npos,
        "overlay survives an outputs filter that drops detections");
  check(filteredText.find("\"detections\"") == std::string::npos,
        "detections stay out of the filtered context");
  check(filteredText.find("\"embedding\":[0.5,0.25]") != std::string::npos,
        "the requested output is still in the context");

  PipelineOutcome failed;
  failed.status = PipelineStatus::StageFailed;
  failed.stageIndex = 1;
  failed.stageCount = 2;
  // Deliberately out of range: the serializer must degrade to "Unknown".
  failed.errorCode = 42;
  failed.message = "model rejected the frame";
  const std::string failedText = pipelineResultJson(failed, 8, 100);
  check(failedText.find("\"status\":\"stageFailed\"") != std::string::npos, "failure status");
  check(failedText.find("\"code\":\"Unknown\"") != std::string::npos,
        "out-of-range error code degrades to Unknown");
  check(failedText.find("\"message\":\"model rejected the frame\"") != std::string::npos,
        "error message present");

  // In range: the name is emitted and matches what core::toString reports, so a
  // stage's failure stays readable without the caller holding the enum.
  failed.errorCode = static_cast<std::int32_t>(core::Error::Code::InferenceFailed);
  const std::string namedText = pipelineResultJson(failed, 8, 100);
  check(namedText.find("\"code\":\"InferenceFailed\"") != std::string::npos,
        "in-range error code is serialized by name");
}

// --- Handle ------------------------------------------------------------------

std::vector<PipelineEntry> entriesFor(std::vector<std::uint64_t> handles, const std::string& context) {
  std::vector<PipelineEntry> entries;
  for (const auto handle : handles) {
    PipelineEntry entry;
    entry.stageHandle = handle;
    entry.context = parsePipelineContext(context);
    entries.push_back(std::move(entry));
  }
  return entries;
}

void testHandleSlot() {
  vision_camera::SchedulerConfig config;
  vision_camera::bridge::SchedulerHandle handle(config);

  auto stage = std::make_shared<NoopStage>();
  const auto stageHandle = vision::stageHandleOf(stage);
  check(stageHandle != 0, "stage registers a handle");

  const auto installed = handle.installPipeline(entriesFor({stageHandle}, R"({"k":1})"));
  check(installed.first == 1, "one stage installed");
  check(installed.second == -1, "no missing index");

  // A handle that was never registered must be reported, not dropped.
  const auto missing = handle.installPipeline(entriesFor({0, stageHandle}, R"({})"));
  check(missing.first == 1, "only the resolvable stage is kept");
  check(missing.second == 0, "missing index names the dead one");

  // Depth-1 slot: a second publish before a take is a drop, not a queue.
  handle.publishResult("{\"n\":1}");
  std::string out;
  std::vector<vision_camera::PipelinePayload> payloads;
  check(handle.takeResult(out, payloads), "first take succeeds");
  check(out == "{\"n\":1}", "first result returned");
  check(!handle.takeResult(out, payloads), "second take finds nothing");

  handle.publishResult("{\"n\":2}");
  handle.publishResult("{\"n\":3}");
  const auto counters = handle.pipelineCounters();
  check(counters.resultDropped == 1, "overwrite counted as dropped");
  check(handle.takeResult(out, payloads) && out == "{\"n\":3}", "newest result wins");

  // Text and bytes are one batch: a publish replaces both, and a take returns
  // both. Mixing frame N's JSON with frame N+1's vectors is the failure this
  // shape avoids.
  std::string outPayloadFree;
  handle.publishResult("{\"n\":4}", {});
  check(handle.takeResult(outPayloadFree, payloads) && outPayloadFree == "{\"n\":4}",
        "empty payload list travels with the JSON");
  check(payloads.empty(), "no payloads taken when none were published");

  vision_camera::PipelinePayload blob;
  blob.key = "embedding";
  blob.rows = 1;
  blob.dims = 3;
  blob.kind = vision::TensorKind::Float32;
  blob.values = {0.25f, -0.5f, 1.0f};
  handle.publishResult("{\"n\":5}", {blob});
  check(handle.takeResult(outPayloadFree, payloads) && outPayloadFree == "{\"n\":5}",
        "JSON comes out with the batch");
  check(payloads.size() == 1 && payloads[0].key == "embedding" && payloads[0].dims == 3,
        "the payload comes out in the same take");
  check(payloads[0].values.size() == 3 && payloads[0].values[1] == -0.5f,
        "values survive the move");

  vision_camera::PipelinePayload mask;
  mask.key = "segments";
  mask.rows = 2;
  mask.dims = 4;
  mask.kind = vision::TensorKind::Uint8;
  mask.bytes = {0, 1, 2, 3, 128, 64, 32, 16};
  handle.publishResult("{\"n\":6}", {mask});
  check(handle.takeResult(outPayloadFree, payloads) && outPayloadFree == "{\"n\":6}",
        "uint8 batch travels with its JSON");
  check(payloads.size() == 1 && payloads[0].kind == vision::TensorKind::Uint8 &&
            payloads[0].bytes.size() == 8 && payloads[0].bytes[4] == 128,
        "mask bytes survive the move with their kind");

  handle.countNoPipeline();
  handle.countFailed();
  const auto after = handle.pipelineCounters();
  check(after.noPipeline == 1, "no-pipeline counter");
  check(after.failed == 1, "failed counter");
}

// --- D5: latency distribution -------------------------------------------------

void testElapsedHistogram() {
  // Buckets double from 1 µs. Upper edges are what a percentile returns, so the
  // expected values below are edges, not samples.
  ElapsedHistogram histogram;
  check(histogram.percentile(0.5) == 0, "empty histogram reports 0, not a made-up time");
  check(histogram.samples() == 0, "empty histogram has no samples");

  // 1 µs lands in the under-bucket, whose edge is the first bucket's edge.
  histogram.record(1000);
  check(histogram.percentile(0.5) == 1024, "1 µs resolves to the 1 µs edge");

  histogram.reset();
  histogram.record(1000);     // bucket 0, edge 1024
  histogram.record(2000);     // bucket 1, edge 2048
  histogram.record(4000);     // bucket 2, edge 4096
  histogram.record(100000);   // 100 µs, bucket 7, edge 131072
  histogram.record(1000000000);  // 1 s, last bucket, edge 2^30

  check(histogram.samples() == 5, "five samples recorded");
  // p50 over five samples is the third one: 4 µs.
  check(histogram.percentile(0.5) == 4096, "p50 is the third sample's bucket edge");
  // p95 must land on the slowest sample, not interpolate below it.
  check(histogram.percentile(0.95) == (std::uint64_t{1} << 30), "p95 covers the slowest sample");
  check(histogram.percentile(0.99) == (std::uint64_t{1} << 30), "p99 covers the slowest sample");
  check(histogram.percentile(1.0) == (std::uint64_t{1} << 30), "p100 is the slowest bucket");
  check(histogram.percentile(-1.0) != 0, "a negative quantile clamps instead of wrapping");
}

void testElapsedWindow() {
  vision_camera::SchedulerConfig config;
  vision_camera::bridge::SchedulerHandle handle(config);

  // Before start(): no window, so no rate. This is the case that would otherwise
  // divide by zero and print "0 fps" for a camera that has not begun.
  const auto before = handle.elapsedSnapshot(1000);
  check(before.windowNs == 0, "no window before start");
  check(before.samples == 0, "no samples before the first frame");

  handle.resetElapsed(1000);
  handle.recordElapsed(5000);
  handle.recordElapsed(5000);

  const auto during = handle.elapsedSnapshot(2000 * 1000);
  check(during.windowNs == 2000 * 1000 - 1000, "window counts from start");
  check(during.samples == 2, "both frames are in the distribution");
  check(during.p50 == 8192, "5 µs resolves to the 8 µs edge");
  check(during.p95 == 8192, "p95 over two equal samples is the same edge");

  // A second start() begins a new window: mixing runs would describe neither.
  handle.resetElapsed(3000);
  const auto after = handle.elapsedSnapshot(3000 + 7);
  check(after.samples == 0, "start() clears the distribution");
  check(after.windowNs == 7, "window restarts from the second start");

  // A clock that goes backwards (monotonic sources never do, but a caller could
  // pass anything) must not report a negative window.
  const auto backwards = handle.elapsedSnapshot(2000);
  check(backwards.windowNs == 0, "a backwards clock yields no window");
}

// --- D5: teardown ------------------------------------------------------------

void testTeardown() {
  const std::size_t baseline = vision::liveStageCount();

  vision_camera::SchedulerConfig config;
  auto handle = std::make_shared<vision_camera::bridge::SchedulerHandle>(config);

  auto stage = std::make_shared<NoopStage>();
  const auto stageHandle = vision::stageHandleOf(stage);
  check(vision::liveStageCount() == baseline + 1, "one live stage while installed");

  handle->installPipeline(entriesFor({stageHandle}, R"({})"));
  // The snapshot retains the stage, so the registry entry is what keeps it
  // resolvable even after the local shared_ptr goes away.
  stage.reset();
  check(vision::resolveStage(stageHandle) != nullptr, "the pipeline keeps the stage alive");

  handle->clearPipeline();
  handle.reset();
  // Nothing else holds the stage now: the registry prunes it on the next query.
  check(vision::resolveStage(stageHandle) == nullptr, "dropping the pipeline releases the stage");
  check(vision::liveStageCount() == baseline, "no stage outlives its owner");
}

void testEmptyPipeline() {
  vision_camera::SchedulerConfig config;
  vision_camera::bridge::SchedulerHandle handle(config);
  const auto installed = handle.installPipeline({});
  check(installed.first == 0, "empty install reports zero stages");
  check(installed.second == -1, "empty install has no missing index");
  const auto snapshot = handle.snapshot();
  check(snapshot != nullptr && !snapshot->runnable(), "empty snapshot is not runnable");
}

}  // namespace

int main() {
  testParseBasics();
  testParseEdges();
  testParseRoundTrip();
  testResultJson();
  testHandleSlot();
  testEmptyPipeline();
  testElapsedHistogram();
  testElapsedWindow();
  testTeardown();

  if (failures == 0) {
    std::printf("pipeline bridge: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "pipeline bridge: %d check(s) failed\n", failures);
  return 1;
}
