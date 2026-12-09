// ------------------------------------------------------------------------------
// The platform bridge's pure-C++ half: the JSON leg (parse on the way in,
// serialize on the way out) and the handle's result slot. No JNI, no Kotlin — what
// is checked here is the part that would otherwise only be tested by a phone.
// ------------------------------------------------------------------------------
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <NitroModules/AnyMap.hpp>

#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/vision/pipeline_stage.hpp"
#include "nitro_onnx/vision_camera/context_binary.hpp"
#include "nitro_onnx/vision_camera/pipeline_frame.hpp"
#include "nitro_onnx/vision_camera/pipeline_json.hpp"
#include "nitro_onnx/vision_camera/pipeline_runner.hpp"
#include "../bridge/SchedulerHandle.hpp"

using namespace nitro_onnx;
using namespace nitro_onnx::vision_camera;
using margelo::nitro::AnyArray;
using margelo::nitro::AnyMap;
using margelo::nitro::AnyObject;
using margelo::nitro::AnyValue;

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

// Reads a frame the way a consumer does: header by fixed offsets, then the key
// table, then sections by dtype. It trusts only the documented layout, because a
// decoder that guesses is how boxes end up on the wrong pixels.
struct FrameView {
  std::vector<std::uint8_t> bytes;

  std::uint16_t u16(std::size_t at) const {
    std::uint16_t value = 0;
    std::memcpy(&value, bytes.data() + at, 2);
    return value;
  }
  std::uint32_t u32(std::size_t at) const {
    std::uint32_t value = 0;
    std::memcpy(&value, bytes.data() + at, 4);
    return value;
  }
  std::uint64_t u64(std::size_t at) const {
    std::uint64_t value = 0;
    std::memcpy(&value, bytes.data() + at, 8);
    return value;
  }
  std::int32_t i32(std::size_t at) const {
    std::int32_t value = 0;
    std::memcpy(&value, bytes.data() + at, 4);
    return value;
  }
  float f32(std::size_t at) const {
    float value = 0.0F;
    std::memcpy(&value, bytes.data() + at, 4);
    return value;
  }

  std::uint16_t keyCount() const { return u16(52); }
  std::uint16_t sectionCount() const { return u16(54); }
  std::uint8_t status() const { return bytes[6]; }
  std::uint64_t sequence() const { return u64(8); }
  std::uint64_t timestamp() const { return u64(16); }
  std::int32_t stageIndex() const { return i32(36); }
  std::int32_t errorCode() const { return i32(40); }

  // The section table starts after the length-prefixed keys, at no fixed offset.
  std::size_t tableStart() const {
    std::size_t cursor = 56;
    for (std::uint16_t i = 0; i < keyCount(); ++i) {
      cursor += 4 + u32(cursor);
    }
    return cursor;
  }
  std::size_t blobStart() const { return tableStart() + sectionCount() * 20U; }

  std::size_t sectionAt(std::uint8_t dtype) const {
    const std::size_t table = tableStart();
    for (std::uint16_t i = 0; i < sectionCount(); ++i) {
      const std::size_t entry = table + i * 20U;
      if (bytes[entry + 2] == dtype) return entry;
    }
    return bytes.size();
  }
  bool has(std::uint8_t dtype) const { return sectionAt(dtype) < bytes.size(); }

  std::vector<std::uint8_t> section(std::uint8_t dtype) const {
    const std::size_t entry = sectionAt(dtype);
    if (entry >= bytes.size()) return {};
    const std::size_t start = blobStart() + u32(entry + 12);
    const std::size_t length = u32(entry + 16);
    if (start + length > bytes.size()) return {};
    return std::vector<std::uint8_t>(bytes.begin() + static_cast<std::ptrdiff_t>(start),
                                     bytes.begin() + static_cast<std::ptrdiff_t>(start + length));
  }
  std::string text(std::uint8_t dtype) const {
    const auto blob = section(dtype);
    return std::string(blob.begin(), blob.end());
  }
};

FrameView readFrame(const std::vector<std::uint8_t>& bytes) {
  FrameView view;
  view.bytes = bytes;
  return view;
}

// The key a section points at, so a test can assert the index, not just that
// some string happens to exist in the table.
std::string keyOfSection(const FrameView& view, std::uint8_t dtype) {
  const std::size_t entry = view.sectionAt(dtype);
  if (entry >= view.bytes.size()) return {};
  const std::uint16_t keyIndex = view.u16(entry);
  std::size_t cursor = 56;
  for (std::uint16_t i = 0; i < view.keyCount(); ++i) {
    const std::uint32_t length = view.u32(cursor);
    cursor += 4;
    if (i == keyIndex) {
      return std::string(view.bytes.begin() + static_cast<std::ptrdiff_t>(cursor),
                         view.bytes.begin() + static_cast<std::ptrdiff_t>(cursor + length));
    }
    cursor += length;
  }
  return {};
}

// One key from the frame's table, so a test can assert a tensor made it out.
bool frameHasKey(const FrameView& view, const std::string& key) {
  std::size_t cursor = 56;
  for (std::uint16_t i = 0; i < view.keyCount(); ++i) {
    const std::uint32_t length = view.u32(cursor);
    cursor += 4;
    const std::string name(
        view.bytes.begin() + static_cast<std::ptrdiff_t>(cursor),
        view.bytes.begin() + static_cast<std::ptrdiff_t>(cursor + length));
    if (name == key) return true;
    cursor += length;
  }
  return false;
}

void testFrameBinary() {
  PipelineOutcome outcome;
  outcome.status = PipelineStatus::Completed;
  outcome.stageCount = 2;
  outcome.elapsedNs = 1234;
  outcome.context = AnyMap::make();
  outcome.context->setString("label", "hello");
  outcome.context->setDouble("score", 0.5);

  const auto frame = readFrame(pipelineFrameBinary(outcome, 7, 99));
  check(frame.bytes.size() > 56, "frame has a header");
  check(frame.bytes[0] == 'N' && frame.bytes[1] == 'X' && frame.bytes[2] == 'R' &&
            frame.bytes[3] == 'F',
        "frame starts with the magic");
  check(frame.u16(4) == kPipelineFrameVersion, "frame carries the layout version");
  check(frame.status() == 0, "completed is status 0");
  check(frame.sequence() == 7, "sequence is carried");
  check(frame.timestamp() == 99, "timestamp is carried");
  check(frame.stageIndex() == -1, "completed frame reports stageIndex -1");
  check(frame.errorCode() == -1, "completed frame reports no error code");
  check(!frame.has(6), "completed frame carries no error message");
  // A context string is not hot enough to leave JSON, so it stays a scalar.
  check(frame.text(5).find("\"label\":\"hello\"") != std::string::npos,
        "non-hot context keys stay in the JSON section");
  // Every frame carries the three fixed sections, empty or not, so a reader can
  // index them without a presence check.
  check(frame.has(3), "context section exists even with no arrays");
  check(frame.has(4), "overlay section exists even when nothing is drawn");

  // A detection becomes one rect in source pixels: the view scales it, so the
  // numbers here must not be normalized.
  PipelineOutcome drawn;
  drawn.status = PipelineStatus::Completed;
  drawn.context = parsePipelineContext(
      R"({"imageWidth":640,"imageHeight":480,"detections":[{"classId":0,"score":0.9,"x0":10,"y0":20,"x1":100,"y1":200}]})");
  const auto drawnFrame = readFrame(pipelineFrameBinary(drawn, 9, 101));
  const auto overlay = drawnFrame.section(4);
  check(overlay.size() >= 4, "overlay section has a count");
  check(overlay.size() >= 4 && [&overlay] {
    std::uint32_t count = 0;
    std::memcpy(&count, overlay.data(), 4);
    return count == 1;
  }(), "one detection is one primitive");
  // kind 0 = rect, then classId, score, u16 pointCount, then the points as f32.
  check(overlay.size() >= 20 && overlay[4] == 0, "a detection is a rect");
  check(overlay.size() >= 20 && [&overlay] {
    float points[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    std::memcpy(points, overlay.data() + 16, sizeof(points));
    return points[0] == 10.0F && points[1] == 20.0F && points[2] == 100.0F &&
           points[3] == 200.0F;
  }(), "rect keeps the detection's source pixels");

  // `outputs` only decides what travels to JS. Overlay reads overlayContext, so a
  // filter that drops detections must not stop the preview drawing.
  PipelineOutcome filtered;
  filtered.status = PipelineStatus::Completed;
  filtered.context = parsePipelineContext(R"({"embedding":[0.5,0.25]})");
  filtered.overlayContext = parsePipelineContext(
      R"({"imageWidth":640,"imageHeight":480,"detections":[{"classId":0,"score":0.9,"x0":10,"y0":20,"x1":100,"y1":200}]})");
  const auto filteredFrame = readFrame(pipelineFrameBinary(filtered, 10, 102));
  check(filteredFrame.has(4), "overlay survives an outputs filter that drops detections");
  vision_camera::PipelinePayload embedding;
  embedding.key = "embedding";
  embedding.rows = 1;
  embedding.dims = 2;
  embedding.kind = vision::TensorKind::Float32;
  embedding.values = {0.5F, 0.25F};
  filtered.payloads.push_back(embedding);
  const auto withTensor = readFrame(pipelineFrameBinary(filtered, 10, 102));
  check(frameHasKey(withTensor, "embedding"), "the requested tensor is a section");
  // The section's key index has to land on its own name even without an error
  // section ahead of it: a frame with no message has three fixed sections, so
  // payloads start at index 3, not 4.
  check(keyOfSection(withTensor, 2) == "embedding",
        "a payload section points at its own key");
  // Every blob starts 4-byte aligned in absolute terms, so a float32 payload can
  // be viewed over the frame instead of copied out of it. The offset alone is
  // relative to the blob area, and the blob area starts after keys of arbitrary
  // length: asserting `offset % 4` passes even when blobStart is 190.
  const std::size_t floatEntry = withTensor.sectionAt(2);
  check(floatEntry < withTensor.bytes.size() &&
            (withTensor.blobStart() + withTensor.u32(floatEntry + 12)) % 4 == 0,
        "float payloads start on an absolute 4-byte boundary");

  // Key lengths decide where the blob area begins, so one key of each residue
  // has to leave the float aligned: 1, 4 and 8 bytes is 13, not a multiple of 4.
  for (const std::string key : {"a", "mask", "segments"}) {
    PipelineOutcome keyed;
    keyed.status = PipelineStatus::Completed;
    vision_camera::PipelinePayload payload;
    payload.key = key;
    payload.rows = 1;
    payload.dims = 1;
    payload.kind = vision::TensorKind::Float32;
    payload.values = {1.0F};
    keyed.payloads.push_back(payload);
    const auto keyedFrame = readFrame(pipelineFrameBinary(keyed, 1, 2));
    const std::size_t entry = keyedFrame.sectionAt(2);
    check(entry < keyedFrame.bytes.size() &&
              (keyedFrame.blobStart() + keyedFrame.u32(entry + 12)) % 4 == 0,
          "a float payload stays aligned when the key is \"" + key + "\"");
  }

  PipelineOutcome failed;
  failed.status = PipelineStatus::StageFailed;
  failed.stageIndex = 1;
  failed.stageCount = 2;
  failed.errorCode = static_cast<std::int32_t>(core::Error::Code::InferenceFailed);
  failed.message = "model rejected the frame";
  const auto failedFrame = readFrame(pipelineFrameBinary(failed, 8, 100));
  check(failedFrame.status() == 3, "stageFailed is status 3");
  check(failedFrame.stageIndex() == 1, "failure names the stage");
  check(failedFrame.errorCode() == failed.errorCode, "error code travels as its ordinal");
  check(failedFrame.text(6) == "model rejected the frame", "error message is its own section");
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
  std::vector<std::uint8_t> out;
  handle.publishFrame({1, 2, 3});
  check(handle.takeFrame(out), "first take succeeds");
  check(out == std::vector<std::uint8_t>({1, 2, 3}), "first frame returned");
  check(!handle.takeFrame(out), "second take finds nothing");

  handle.publishFrame({4});
  handle.publishFrame({5, 6});
  const auto counters = handle.pipelineCounters();
  check(counters.resultDropped == 1, "overwrite counted as dropped");
  check(handle.takeFrame(out) && out == std::vector<std::uint8_t>({5, 6}),
        "newest frame wins");

  // One blob per frame is the whole point: tensors, meta and overlay cannot be
  // paired with another frame's bytes, because there is nothing to pair.
  handle.publishFrame({});
  check(handle.takeFrame(out) && out.empty(), "an empty frame is a frame");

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


// The binary leg: the encoder has to be readable by a decoder that only knows
// the documented layout, and the pruned JSON must not carry a second copy of
// what the payload already holds.
namespace {

void testContextBinary() {
  auto map = AnyMap::make();
  AnyArray lines;
  {
    AnyObject line;
    line.emplace("text", AnyValue{std::string("A-1234")});
    line.emplace("score", AnyValue{0.875});
    line.emplace("x0", AnyValue{10.0});
    line.emplace("y0", AnyValue{20.0});
    line.emplace("x1", AnyValue{110.0});
    line.emplace("y1", AnyValue{60.0});
    lines.emplace_back(AnyValue{line});
  }
  map->setArray("text", lines);

  AnyArray detections;
  {
    AnyObject box;
    box.emplace("classId", AnyValue{static_cast<std::int64_t>(2)});
    box.emplace("score", AnyValue{0.5});
    box.emplace("x0", AnyValue{1.0});
    box.emplace("y0", AnyValue{2.0});
    box.emplace("x1", AnyValue{3.0});
    box.emplace("y1", AnyValue{4.0});
    detections.emplace_back(AnyValue{box});
  }
  map->setArray("detections", detections);
  map->setDouble("width", 640.0);

  const auto payload = encodeContextPayload(map);
  check(payload.size() >= 12, "payload has a header and both count fields");
  check(payload[0] == 'N' && payload[1] == 'X' && payload[2] == 'C' && payload[3] == 'B',
        "payload starts with the magic");
  check(payload[4] == 1 && payload[5] == 0, "payload carries version 1");

  // Decode with a cursor that only trusts the documented order.
  std::size_t cursor = 8;
  auto readU32 = [&payload, &cursor]() {
    std::uint32_t value = 0;
    std::memcpy(&value, payload.data() + cursor, 4);
    cursor += 4;
    return value;
  };
  auto readF32 = [&payload, &cursor]() {
    float value = 0.0F;
    std::memcpy(&value, payload.data() + cursor, 4);
    cursor += 4;
    return value;
  };
  auto readString = [&payload, &cursor](std::uint32_t length) {
    std::string text(payload.data() + cursor, payload.data() + cursor + length);
    cursor += length;
    return text;
  };

  const auto lineCount = readU32();
  check(lineCount == 1, "one text line encoded");
  const auto textLength = readU32();
  check(readString(textLength) == "A-1234", "text survives the encoding");
  check(std::abs(readF32() - 0.875F) < 1e-6F, "score encoded as f32");
  check(std::abs(readF32() - 10.0F) < 1e-6F, "x0 encoded");
  check(std::abs(readF32() - 20.0F) < 1e-6F, "y0 encoded");
  check(std::abs(readF32() - 110.0F) < 1e-6F, "x1 encoded");
  check(std::abs(readF32() - 60.0F) < 1e-6F, "y1 encoded");

  const auto detectionCount = readU32();
  check(detectionCount == 1, "one detection encoded");
  const auto classId = readU32();
  check(static_cast<std::int32_t>(classId) == 2, "classId encoded");
  check(std::abs(readF32() - 0.5F) < 1e-6F, "detection score encoded");
  check(std::abs(readF32() - 1.0F) < 1e-6F, "detection x0 encoded");
  check(std::abs(readF32() - 2.0F) < 1e-6F, "detection y0 encoded");
  check(std::abs(readF32() - 3.0F) < 1e-6F, "detection x1 encoded");
  check(std::abs(readF32() - 4.0F) < 1e-6F, "detection y1 encoded");
  // No quad and no keypoints on this box, so the two tail fields are the
  // presence byte and a zero count, and the buffer ends exactly there.
  check(payload[cursor] == 0, "quad flag is zero when the box has no corners");
  cursor += 1;
  check(readU32() == 0, "keypoint count is zero for a plain box");
  check(cursor == payload.size(), "the payload ends after the last record");

  // The frame keeps the same split: the hot keys are one context section, the
  // scalar keys stay JSON, and neither carries a second copy of the other.
  PipelineOutcome outcome;
  outcome.status = PipelineStatus::Completed;
  outcome.stageCount = 1;
  outcome.context = map;
  const auto frame = readFrame(pipelineFrameBinary(outcome, 7, 8));
  check(frame.has(3), "the hot arrays become a context section");
  check(frame.text(5).find("\"width\":640") != std::string::npos,
        "non-hot context keys stay in the JSON section");
  check(frame.text(5).find("A-1234") == std::string::npos, "text left the JSON section");
  check(frame.text(5).find("\"detections\"") == std::string::npos,
        "detections left the JSON section");
  check(frame.text(5).find("\"text\"") == std::string::npos,
        "the text array is not duplicated as JSON");
}

}  // namespace

}  // namespace

int main() {
  testParseBasics();
  testParseEdges();
  testParseRoundTrip();
  testFrameBinary();
  testHandleSlot();
  testEmptyPipeline();
  testContextBinary();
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
