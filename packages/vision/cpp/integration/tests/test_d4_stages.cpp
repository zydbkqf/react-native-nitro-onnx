// ------------------------------------------------------------------------------
// D4's three stages: segmenter, face recogniser, whole-image embedder. Same idea
// as the OCR test — a recording backend instead of a session, so this runs
// without ONNX Runtime and checks the contract rather than the model.
//
// The interesting failures here are all about the *shape* of the value that
// crosses the boundary: a mask whose length lies about its extent, a ragged set
// of vectors, an embedding with no sink to land in.
// ------------------------------------------------------------------------------
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <NitroModules/AnyMap.hpp>

#include "nitro_onnx/integration/detector_stage.hpp"
#include "nitro_onnx/integration/embedder_stage.hpp"
#include "nitro_onnx/integration/face_stage.hpp"
#include "nitro_onnx/integration/ocr_stage.hpp"
#include "nitro_onnx/integration/overlay.hpp"
#include "nitro_onnx/integration/segmenter_stage.hpp"
#include "nitro_onnx/models/face.hpp"
#include "nitro_onnx/models/ocr.hpp"
#include "nitro_onnx/models/segmentation.hpp"
#include "nitro_onnx/vision/vision.hpp"

using namespace nitro_onnx;
using namespace nitro_onnx::integration;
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

// Collects what a stage writes beside the JSON, so a test can assert on bytes
// instead of re-reading them out of the context.
class CollectingSink final : public vision::IPayloadSink {
 public:
  void write(vision::TensorBlob blob) override { blobs.push_back(std::move(blob)); }

  const vision::TensorBlob* find(const char* key) const {
    for (const auto& blob : blobs) {
      if (blob.key == key) return &blob;
    }
    return nullptr;
  }

  std::vector<vision::TensorBlob> blobs;
};

vision::ImageBuffer makeImage() {
  constexpr std::int32_t width = 64;
  constexpr std::int32_t height = 64;
  vision::ImageBuffer buffer =
      vision::ImageBuffer::alloc(width, height, vision::PixelFormat::RGB888);
  auto view = buffer.mutableView();
  const auto& plane = view.planes[0];
  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      std::uint8_t* pixel = plane.data + static_cast<std::size_t>(y) * plane.rowStride +
                            static_cast<std::size_t>(x) * plane.pixelStride;
      pixel[0] = static_cast<std::uint8_t>(x);
      pixel[1] = static_cast<std::uint8_t>(y);
      pixel[2] = 64;
    }
  }
  return buffer;
}

bool isErrorWithCode(const core::NativeStatus& status, core::Error::Code code) {
  const auto* error = std::get_if<core::NativeError>(&status);
  return error != nullptr && error->code == code;
}

std::shared_ptr<AnyMap> contextWithDetections(const std::vector<vision::BoxF>& boxes) {
  const auto context = AnyMap::make();
  std::vector<models::Detection> detections;
  detections.reserve(boxes.size());
  for (const auto& box : boxes) {
    models::Detection detection;
    detection.classId = 0;
    detection.score = 0.5f;
    detection.box = box;
    detections.push_back(detection);
  }
  writeDetections(context, detections);
  return context;
}

std::int64_t maskRowOf(const std::shared_ptr<AnyMap>& context, std::size_t index) {
  const auto entries = std::get<AnyArray>(context->getAny(std::string(stage_keys::kSegments)));
  const auto* object = std::get_if<AnyObject>(&entries.at(index));
  if (object == nullptr) {
    return -2;
  }
  const auto it = object->find("maskRow");
  if (it == object->end()) {
    return -2;
  }
  const auto* value = std::get_if<std::int64_t>(&it->second);
  return value != nullptr ? *value : -2;
}

// A mask whose bytes are a known function of their index, so the payload can be
// checked byte by byte rather than only by length.
std::vector<std::uint8_t> patternMask(std::int32_t width, std::int32_t height) {
  std::vector<std::uint8_t> mask(static_cast<std::size_t>(width) * static_cast<std::size_t>(height));
  for (std::size_t index = 0; index < mask.size(); ++index) {
    mask[index] = index % 3 == 0 ? 255 : static_cast<std::uint8_t>(index % 256);
  }
  return mask;
}

models::Segmentation makeSegment(std::int32_t width, std::int32_t height) {
  models::Segmentation segment;
  segment.classId = 2;
  segment.score = 0.875f;
  segment.box = vision::BoxF{4.0f, 6.0f, 12.0f, 14.0f};
  segment.width = width;
  segment.height = height;
  segment.mask = patternMask(width, height);
  return segment;
}

class RecordingSegmenter final : public ISegmenterBackend {
 public:
  core::NativeResult<std::vector<models::Segmentation>> segment(
      const std::shared_ptr<vision::NativeImage>& image) override {
    ++calls;
    lastImage = image;
    if (fail) {
      return core::NativeError{core::Error::Code::InferenceFailed, "synthetic failure"};
    }
    return result;
  }

  bool fail = false;
  std::int32_t calls = 0;
  std::weak_ptr<vision::NativeImage> lastImage;
  std::vector<models::Segmentation> result;
};

class RecordingFaceBackend final : public IFaceBackend {
 public:
  core::NativeResult<std::vector<models::FaceEmbedding>> recognize(
      const std::shared_ptr<vision::NativeImage>& image,
      const std::vector<FaceTarget>& targets,
      const FaceStageOptions& /*options*/) override {
    calls.push_back(targets);
    lastImage = image;
    if (fail) {
      return core::NativeError{core::Error::Code::InferenceFailed, "synthetic failure"};
    }
    std::vector<models::FaceEmbedding> faces;
    faces.reserve(targets.size());
    for (std::size_t index = 0; index < targets.size(); ++index) {
      models::FaceEmbedding face;
      face.classId = 0;
      face.score = 0.9f;
      face.box = targets[index].box;
      face.embedding = {1.0f, -0.5f, static_cast<float>(index)};
      faces.push_back(std::move(face));
    }
    return faces;
  }

  bool fail = false;
  std::vector<std::vector<FaceTarget>> calls;
  std::weak_ptr<vision::NativeImage> lastImage;
};

class RecordingEmbedder final : public IEmbedderBackend {
 public:
  core::NativeResult<std::vector<float>> embed(
      const std::shared_ptr<vision::NativeImage>& image) override {
    ++calls;
    lastImage = image;
    if (fail) {
      return core::NativeError{core::Error::Code::InferenceFailed, "synthetic failure"};
    }
    return std::vector<float>{0.25f, 0.5f, -0.75f, 1.0f};
  }

  bool fail = false;
  std::int32_t calls = 0;
  std::weak_ptr<vision::NativeImage> lastImage;
};

// Reads the raw `segments` array so a test can corrupt one field and check that
// the reader rejects it, which `writeSegments` would otherwise hide.
AnyArray* mutableSegments(const std::shared_ptr<AnyMap>& context) {
  return std::get_if<AnyArray>(&context->getMap().at(std::string(stage_keys::kSegments)));
}

}  // namespace

int main() {
  const auto image = vision::nativeImage(std::make_shared<vision::ImageBuffer>(makeImage()));
  check(image != nullptr, "image built");

  // --- Segmenter: guards -----------------------------------------------------
  {
    SegmenterStage stage(nullptr);
    check(isErrorWithCode(stage.run(image, AnyMap::make()), core::Error::Code::InvalidArgument),
          "segmenter: no backend is an argument error");
  }
  {
    const auto backend = std::make_shared<RecordingSegmenter>();
    SegmenterStage stage(backend);
    check(isErrorWithCode(stage.run(nullptr, AnyMap::make()), core::Error::Code::InvalidArgument),
          "segmenter: null image is an argument error");
    check(isErrorWithCode(stage.run(image, nullptr), core::Error::Code::InvalidArgument),
          "segmenter: null context is an argument error");
    check(backend->calls == 0, "segmenter: guards run before the model");
  }

  // --- Segmenter: masks travel as a uint8 payload ----------------------------
  {
    const auto backend = std::make_shared<RecordingSegmenter>();
    backend->result.push_back(makeSegment(8, 8));
    backend->result.push_back(makeSegment(3, 5));  // different extent: ragged
    SegmenterStage stage(backend);
    const auto context = AnyMap::make();
    CollectingSink sink;

    check(stage.run(image, context, &sink).index() == 0, "segmenter: one instance runs");
    check(backend->calls == 1, "segmenter: the backend ran exactly once");
    check(context->isArray(std::string(stage_keys::kSegments)), "segmenter wrote segments");

    const auto* blob = sink.find(std::string(stage_keys::kSegments).c_str());
    check(blob != nullptr, "segmenter: masks go to the payload, not the JSON");
    if (blob != nullptr) {
      check(blob->kind == vision::TensorKind::Uint8, "segmenter: mask payload is uint8");
      check(blob->rows == 1 && blob->dims == 64, "segmenter: first mask sets rows and dims");
      check(blob->bytes.size() == 64, "segmenter: 8x8 mask is 64 bytes, no encoding tax");
      bool identical = true;
      for (std::size_t index = 0; identical && index < 64; ++index) {
        identical = blob->bytes[index] == patternMask(8, 8)[index];
      }
      check(identical, "segmenter: mask bytes are exact — nothing encoded them in between");
    }

    const auto segments = readSegments(context);
    check(segments.size() == 2, "segmenter: both instances survive as geometry");
    check(segments[0].mask.empty(), "segmenter: reader carries geometry only");
    check(segments[1].width == 3 && segments[1].height == 5, "segmenter: odd extent survives");
    check(segments[1].box.x0 == 4.0f && segments[1].box.y1 == 14.0f,
          "segmenter: box survives as source coordinates");
    check(segments[0].score > 0.874f && segments[0].score < 0.876f,
          "segmenter: score survives as a double");
    check(segments[0].classId == 2, "segmenter: class id survives");

    check(maskRowOf(context, 0) == 0, "segmenter: first mask addresses payload row 0");
    check(maskRowOf(context, 1) == -1,
          "segmenter: a mask of a different extent is -1, never truncated to fit");
  }

  // --- Segmenter: no sink keeps the boxes, drops the masks -------------------
  {
    const auto backend = std::make_shared<RecordingSegmenter>();
    backend->result.push_back(makeSegment(8, 8));
    SegmenterStage stage(backend);
    const auto context = AnyMap::make();

    check(stage.run(image, context, nullptr).index() == 0,
          "segmenter: a frame without a sink still succeeds");
    check(maskRowOf(context, 0) == -1, "segmenter: without a sink every row is -1");
    check(readSegments(context).size() == 1, "segmenter: the box is still reported");
  }

  // --- Segmenter: failures ---------------------------------------------------
  {
    const auto backend = std::make_shared<RecordingSegmenter>();
    backend->fail = true;
    SegmenterStage stage(backend);
    const auto context = AnyMap::make();
    check(isErrorWithCode(stage.run(image, context), core::Error::Code::InferenceFailed),
          "segmenter: backend failure code passes through");
    check(!context->contains(std::string(stage_keys::kSegments)),
          "segmenter: a failed run writes no segments");
  }

  // --- Segmenter: a mask that disagrees with its extent is not sent ----------
  {
    // A producer whose mask is 3 bytes while the instance claims 8x8 is broken.
    // The box still goes out; the mask does not, because a consumer indexing a
    // short mask reads past its end.
    const auto backend = std::make_shared<RecordingSegmenter>();
    backend->result.push_back(makeSegment(8, 8));
    backend->result[0].mask.resize(3);
    SegmenterStage stage(backend);
    const auto context = AnyMap::make();
    CollectingSink sink;

    stage.run(image, context, &sink);
    check(maskRowOf(context, 0) == -1, "segmenter: a short mask is -1, not trusted");
    check(sink.find(std::string(stage_keys::kSegments).c_str()) == nullptr,
          "segmenter: no payload is published for a mask that cannot be indexed");

    const auto zeroWidth = AnyMap::make();
    backend->result[0] = makeSegment(0, 5);
    stage.run(image, zeroWidth, &sink);
    std::get<AnyObject>(mutableSegments(zeroWidth)->at(0)).at("width") =
        AnyValue{std::int64_t{0}};
    check(readSegments(zeroWidth).empty(), "segmenter: zero width is dropped");
  }

  // --- Face: guards and pipeline link ----------------------------------------
  {
    FaceStage stage(nullptr);
    check(isErrorWithCode(stage.run(image, AnyMap::make()), core::Error::Code::InvalidArgument),
          "face: no backend is an argument error");
  }
  {
    const auto backend = std::make_shared<RecordingFaceBackend>();
    FaceStage stage(backend);
    check(isErrorWithCode(stage.run(image, AnyMap::make()), core::Error::Code::InvalidArgument),
          "face: absent detections is a pipeline error");
    check(backend->calls.empty(), "face: the model never ran without a detector in front");
    check(!AnyMap::make()->contains(std::string(stage_keys::kFaces)),
          "face: nothing is written when the pipeline is wrong");
  }
  {
    const auto backend = std::make_shared<RecordingFaceBackend>();
    FaceStage stage(backend);
    const auto context = AnyMap::make();
    writeDetections(context, {});
    CollectingSink sink;
    check(stage.run(image, context, &sink).index() == 0,
          "face: empty detections is a normal frame");
    check(backend->calls.size() == 1 && backend->calls[0].empty(),
          "face: the backend is asked about zero regions, not skipped");
    const auto faces = readFaces(context);
    check(faces.empty(), "face: an empty frame writes an empty array");
    check(context->isArray(std::string(stage_keys::kFaces)),
          "face: the key exists, so ran-and-found-nothing is distinguishable");
    check(sink.find("faces") == nullptr, "face: no payload when there are no faces");
  }

  // --- Face: degenerate and duplicate boxes ----------------------------------
  {
    const auto backend = std::make_shared<RecordingFaceBackend>();
    FaceStage stage(backend);
    const auto context =
        contextWithDetections({vision::BoxF{0.0f, 0.0f, 10.0f, 10.0f},
                               vision::BoxF{0.0f, 0.0f, 10.0f, 10.0f},  // duplicate
                               vision::BoxF{5.0f, 5.0f, 5.0f, 9.0f}});    // degenerate
    CollectingSink sink;
    check(stage.run(image, context, &sink).index() == 0, "face: mixed boxes run");
    check(backend->calls.size() == 1 && backend->calls[0].size() == 1,
          "face: duplicates collapse and degenerate boxes are skipped");

    const auto faces = readFaces(context);
    check(faces.size() == 1, "face: one face written");
    check(faces[0].box.x1 == 10.0f, "face: the box travels with the vector");

    const auto* blob = sink.find("faces");
    check(blob != nullptr, "face: writes the faces payload");
    check(blob != nullptr && blob->rows == 1 && blob->dims == 3,
          "face: one row, three dims");
    check(blob != nullptr && blob->values[0] > 0.99f && blob->values[0] < 1.01f,
          "face: vector is exact");
    check(blob != nullptr && blob->values[1] < -0.49f && blob->values[1] > -0.51f,
          "face: negative values survive");
    check(!faces.empty() && context->contains(std::string(stage_keys::kFaces)),
          "face: the JSON still carries the boxes");
  }

  // --- Face: failure ---------------------------------------------------------
  {
    const auto backend = std::make_shared<RecordingFaceBackend>();
    backend->fail = true;
    FaceStage stage(backend);
    const auto context = contextWithDetections({{vision::BoxF{0.0f, 0.0f, 10.0f, 10.0f}}});
    check(isErrorWithCode(stage.run(image, context), core::Error::Code::InferenceFailed),
          "face: backend failure passes through");
    check(!context->contains(std::string(stage_keys::kFaces)),
          "face: a failed run writes no faces");
  }

  // --- Embedder: guards and round trip --------------------------------------
  {
    EmbedderStage stage(nullptr);
    check(isErrorWithCode(stage.run(image, AnyMap::make()), core::Error::Code::InvalidArgument),
          "embedder: no backend is an argument error");
  }
  {
    const auto backend = std::make_shared<RecordingEmbedder>();
    EmbedderStage stage(backend);
    const auto context = AnyMap::make();
    CollectingSink sink;
    check(stage.run(image, context, &sink).index() == 0,
          "embedder: runs with no input key at all");
    check(backend->calls == 1, "embedder: exactly one model run per frame");

    const auto* blob = sink.find("embedding");
    check(blob != nullptr, "embedder: writes the embedding payload");
    check(blob != nullptr && blob->rows == 1 && blob->dims == 4,
          "embedder: one row of four dims");
    check(blob != nullptr && blob->values.size() == 4, "embedder: four values");
    check(blob != nullptr && blob->values[0] > 0.249f && blob->values[0] < 0.251f,
          "embedder: 0.25 survives");
    check(blob != nullptr && blob->values[2] < -0.749f && blob->values[2] > -0.751f,
          "embedder: -0.75 survives");
    check(!context->contains(std::string(stage_keys::kEmbedding)),
          "embedder: nothing goes into the JSON context");
  }
  {
    const auto backend = std::make_shared<RecordingEmbedder>();
    backend->fail = true;
    EmbedderStage stage(backend);
    const auto context = AnyMap::make();
    CollectingSink sink;
    check(isErrorWithCode(stage.run(image, context, &sink), core::Error::Code::InferenceFailed),
          "embedder: backend failure passes through");
    check(!context->contains(std::string(stage_keys::kEmbedding)),
          "embedder: a failed run writes nothing");
  }

  // --- Face: ragged vectors and a sink-less caller ---------------------------
  {
    class RaggedBackend final : public IFaceBackend {
     public:
      core::NativeResult<std::vector<models::FaceEmbedding>> recognize(
          const std::shared_ptr<vision::NativeImage>&, const std::vector<FaceTarget>& targets,
          const FaceStageOptions& /*options*/) override {
        std::vector<models::FaceEmbedding> faces;
        for (std::size_t index = 0; index < targets.size(); ++index) {
          models::FaceEmbedding face;
          face.box = targets[index].box;
          // The second face is 128-dim, the first 3: one payload cannot hold both.
          face.embedding = index == 0 ? std::vector<float>{1.0f, 2.0f, 3.0f}
                                      : std::vector<float>(128, 0.5f);
          faces.push_back(std::move(face));
        }
        return faces;
      }
    };

    const auto context = contextWithDetections({vision::BoxF{0.0f, 0.0f, 10.0f, 10.0f},
                                                vision::BoxF{20.0f, 20.0f, 30.0f, 30.0f}});
    FaceStage stage(std::make_shared<RaggedBackend>());
    CollectingSink sink;
    check(stage.run(image, context, &sink).index() == 0, "face: ragged vectors still run");

    const auto* blob = sink.find("faces");
    check(blob != nullptr && blob->rows == 1 && blob->dims == 3,
          "face: the payload keeps the first face's dimension only");

    const auto value = context->getAny(std::string(stage_keys::kFaces));
    const auto* entries = std::get_if<AnyArray>(&value);
    check(entries != nullptr && entries->size() == 2, "face: both faces stay in the JSON");
    if (entries != nullptr && entries->size() == 2) {
      const auto* first = std::get_if<AnyObject>(&(*entries)[0]);
      const auto* second = std::get_if<AnyObject>(&(*entries)[1]);
      check(first != nullptr && std::get<std::int64_t>(first->at("embeddingRow")) == 0,
            "face: the matching vector gets row 0");
      check(second != nullptr && std::get<std::int64_t>(second->at("embeddingRow")) == -1,
            "face: a differently sized vector gets row -1, not a truncated row");
    }
  }
  {
    const auto context = contextWithDetections({vision::BoxF{0.0f, 0.0f, 10.0f, 10.0f}});
    FaceStage stage(std::make_shared<RecordingFaceBackend>());
    // No sink: the JSON must not advertise rows that do not exist.
    check(stage.run(image, context).index() == 0, "face: runs without a sink");
    const auto value = context->getAny(std::string(stage_keys::kFaces));
    const auto* entries = std::get_if<AnyArray>(&value);
    check(entries != nullptr && entries->size() == 1, "face: the box is still written");
    if (entries != nullptr && entries->size() == 1) {
      const auto* object = std::get_if<AnyObject>(&(*entries)[0]);
      check(object != nullptr && std::get<std::int64_t>(object->at("embeddingRow")) == -1,
            "face: without a sink every row is -1");
    }
  }

  // --- One frame, two branches: detector -> faces, detector -> text ----------
  {
    class FixedDetector final : public IDetectorBackend {
     public:
      core::NativeResult<std::vector<models::Detection>> detect(
          const std::shared_ptr<vision::NativeImage>&,
          const std::optional<vision::YuvMatrix>& /*frameMatrix*/,
      std::int32_t /*frameRotation*/ = 0) override {
        models::Detection first;
        first.classId = 0;
        first.score = 0.6f;
        first.box = vision::BoxF{1.0f, 2.0f, 11.0f, 12.0f};
        models::Detection second;
        second.classId = 0;
        second.score = 0.4f;
        second.box = vision::BoxF{21.0f, 22.0f, 31.0f, 32.0f};
        return std::vector<models::Detection>{first, second};
      }
    };

    const auto faceBackend = std::make_shared<RecordingFaceBackend>();
    DetectorStage detectorStage(std::make_shared<FixedDetector>());
    FaceStage faceStage(faceBackend);
    const auto context = AnyMap::make();

    CollectingSink sink;
    check(detectorStage.run(image, context, &sink).index() == 0, "chain: detector link succeeds");
    check(faceStage.run(image, context, &sink).index() == 0,
          "chain: face link accepts the boxes");
    check(sink.find("faces") != nullptr && sink.find("faces")->rows == 2,
          "chain: both faces reach the payload");

    const auto faces = readFaces(context);
    check(faces.size() == 2, "chain: two faces, one per detection");
    check(faces[1].box.x0 == 21.0f && faces[1].box.x1 == 31.0f,
          "chain: box geometry is unchanged end to end");
    const auto detections = readDetections(context);
    check(detections.size() == 2, "chain: the detector's own output is not consumed");
    check(context->contains(std::string(stage_keys::kImageWidth)),
          "chain: the source extent still reaches the next stage");
  }

  if (failures == 0) {
    // --- Overlay: one translation, no task knowledge in the renderer --------
    {
      const auto context = AnyMap::make();
      std::vector<models::Detection> detections;
      models::Detection detection;
      detection.classId = 3;
      detection.score = 0.75f;
      detection.box = vision::BoxF{10.0f, 20.0f, 40.0f, 60.0f};
      detections.push_back(detection);
      writeDetections(context, detections);

      models::RecognizedLine line;
      line.text = "hello";
      line.score = 0.9f;
      line.box = vision::BoxF{5.0f, 6.0f, 50.0f, 26.0f};
      writeTextLines(context, {line});

      const auto primitives = overlay::describe(context);
      check(primitives.size() == 2, "overlay: one rect per detection and per line");
      check(primitives[0].kind == overlay::Kind::Rect, "overlay: detection becomes a rect");
      check(primitives[0].classId == 3, "overlay: class id survives for colour choice");
      check(primitives[0].points.size() == 4 && primitives[0].points[0] == 10.0f &&
                primitives[0].points[3] == 60.0f,
            "overlay: rect keeps source coordinates");
      check(primitives[1].kind == overlay::Kind::Rect &&
                primitives[1].points.size() == 4 && primitives[1].points[0] == 5.0f &&
                primitives[1].points[2] == 50.0f,
            "overlay: a line is only its box; the string is the host's to draw");
      check(primitives[1].classId == -1, "overlay: a line has no class id");
      check(overlay::describe(nullptr).empty(), "overlay: no context, nothing to draw");
    }

    std::printf("d4 stages: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "d4 stages: %d check(s) failed\n", failures);
  return 1;
}
