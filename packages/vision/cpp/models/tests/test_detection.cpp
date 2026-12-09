#include <cmath>
#include <cstdio>
#include <functional>
#include <vector>

#include "nitro_onnx/models/detection.hpp"
#include "nitro_onnx/models/error.hpp"

namespace {

int failures = 0;

void check(bool condition, const char* message) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAIL: %s\n", message);
  }
}

bool near(float a, float b, float tolerance = 1e-4f) { return std::fabs(a - b) <= tolerance; }

bool throwsCode(const std::function<void()>& body, nitro_onnx::models::Error::Code expected) {
  try {
    body();
  } catch (const nitro_onnx::models::Error& error) {
    return error.code() == expected;
  }
  return false;
}

nitro_onnx::core::TensorView viewOf(const std::vector<float>& values,
                                    std::vector<std::int64_t> shape) {
  nitro_onnx::core::TensorView view;
  view.data = values.data();
  view.bytes = values.size() * sizeof(float);
  view.shape = std::move(shape);
  view.dtype = nitro_onnx::core::DType::Float32;
  return view;
}

// An identity plan over `width` x `height`: model input coordinates are source
// coordinates, which is what a Stretch-to-same-size plan produces.
nitro_onnx::vision::ImageGeometry identity(int width, int height) {
  return nitro_onnx::vision::ImageGeometry::fromAffine(width, height, width, height, 1.0f, 1.0f,
                                                       0.0f, 0.0f);
}

// One anchor in channel-first form [1, 4 + classes, anchors]:
// (cx, cy, w, h, class scores...).
void putChannelFirst(std::vector<float>& data, std::int64_t channels, std::int64_t anchors,
                     std::int64_t anchor, float cx, float cy, float w, float h,
                     const std::vector<float>& classes) {
  data[static_cast<std::size_t>(0) * anchors + anchor] = cx;
  data[static_cast<std::size_t>(1) * anchors + anchor] = cy;
  data[static_cast<std::size_t>(2) * anchors + anchor] = w;
  data[static_cast<std::size_t>(3) * anchors + anchor] = h;
  for (std::size_t c = 0; c < classes.size(); ++c) {
    data[(4 + c) * anchors + anchor] = classes[c];
  }
  (void)channels;
}

void putCandidateFirst(std::vector<float>& data, std::int64_t channels, std::int64_t anchors,
                       std::int64_t anchor, float cx, float cy, float w, float h,
                       const std::vector<float>& classes) {
  const std::size_t row = static_cast<std::size_t>(anchor) * channels;
  data[row + 0] = cx;
  data[row + 1] = cy;
  data[row + 2] = w;
  data[row + 3] = h;
  for (std::size_t c = 0; c < classes.size(); ++c) {
    data[row + 4 + c] = classes[c];
  }
  (void)anchors;
}

}  // namespace

int main() {
  using nitro_onnx::models::detectYolo;
  using nitro_onnx::models::DetectionOptions;

  // ---- channel-first raw output: threshold, per-class NMS, class separation --
  {
    // 2 classes, 10 anchors (the anchor axis is the longer one, as in a real
    // 84 x 8400 output). Anchors 0 and 1 overlap in the same class (one must
    // go), anchor 2 overlaps them in the other class (must stay), anchor 3 is
    // below the threshold, anchor 4 is a separate object, 5..9 are empty.
    constexpr std::int64_t channels = 6;
    constexpr std::int64_t anchors = 10;
    std::vector<float> data(static_cast<std::size_t>(channels) * anchors, 0.0f);
    putChannelFirst(data, channels, anchors, 0, 100.0f, 100.0f, 40.0f, 40.0f, {0.9f, 0.1f});
    putChannelFirst(data, channels, anchors, 1, 104.0f, 104.0f, 40.0f, 40.0f, {0.8f, 0.1f});
    putChannelFirst(data, channels, anchors, 2, 100.0f, 100.0f, 40.0f, 40.0f, {0.1f, 0.85f});
    putChannelFirst(data, channels, anchors, 3, 300.0f, 300.0f, 20.0f, 20.0f, {0.2f, 0.1f});
    putChannelFirst(data, channels, anchors, 4, 200.0f, 200.0f, 20.0f, 20.0f, {0.05f, 0.7f});

    const auto view = viewOf(data, {1, channels, anchors});
    const auto detections = detectYolo(view, identity(400, 400));

    check(detections.size() == 3, "threshold and NMS leave three boxes");
    check(detections[0].classId == 0 && near(detections[0].score, 0.9f), "the best box comes first");
    // Both overlapping same-class boxes collapse to the higher score.
    int classZeroCount = 0;
    int classOneCount = 0;
    for (const auto& detection : detections) {
      if (detection.classId == 0) {
        ++classZeroCount;
      } else {
        ++classOneCount;
      }
    }
    check(classZeroCount == 1, "same-class duplicates are suppressed");
    check(classOneCount == 2, "a different class on the same spot survives");
    check(detections[0].box.x0 < detections[0].box.x1, "boxes come back xyxy");
    check(near(detections[0].box.x0, 80.0f) && near(detections[0].box.y0, 80.0f),
          "centre-xywh becomes xyxy");
  }

  // ---- the transposed layout must decode identically -----------------------
  {
    constexpr std::int64_t channels = 6;
    constexpr std::int64_t anchors = 10;
    std::vector<float> firstLayout(static_cast<std::size_t>(channels) * anchors, 0.0f);
    std::vector<float> candidateLayout(static_cast<std::size_t>(channels) * anchors, 0.0f);
    putChannelFirst(firstLayout, channels, anchors, 0, 100.0f, 100.0f, 40.0f, 40.0f, {0.9f, 0.1f});
    putCandidateFirst(candidateLayout, channels, anchors, 0, 100.0f, 100.0f, 40.0f, 40.0f,
                      {0.9f, 0.1f});
    putChannelFirst(firstLayout, channels, anchors, 4, 200.0f, 200.0f, 20.0f, 20.0f, {0.05f, 0.7f});
    putCandidateFirst(candidateLayout, channels, anchors, 4, 200.0f, 200.0f, 20.0f, 20.0f,
                      {0.05f, 0.7f});

    const auto a = detectYolo(viewOf(firstLayout, {1, channels, anchors}), identity(400, 400));
    const auto b = detectYolo(viewOf(candidateLayout, {1, anchors, channels}), identity(400, 400));
    check(a.size() == 2 && b.size() == 2, "both layouts produce two boxes");
    check(a.size() == b.size() && near(a[0].box.x0, b[0].box.x0) && near(a[1].classId, b[1].classId),
          "channel-first and candidate-first agree");
  }

  // ---- letterbox geometry maps boxes back to the source extent -------------
  {
    // 1920x1080 letterboxed into 640x640: realized 640x360, padTop 140.
    const nitro_onnx::vision::ImageGeometry geometry =
        nitro_onnx::vision::ImageGeometry::fromAffine(1920, 1080, 640, 640, 640.0f / 1920.0f,
                                                      640.0f / 1920.0f, 0.0f, 140.0f);
    std::vector<float> data(6 * 10, 0.0f);
    putChannelFirst(data, 6, 10, 0, 320.0f, 320.0f, 64.0f, 64.0f, {0.9f, 0.1f});

    const auto detections = detectYolo(viewOf(data, {1, 6, 10}), geometry);
    check(detections.size() == 1, "the letterboxed box is kept");
    // x: (320 - 32) / (1/3) = 864, width 64 / (1/3) = 192
    check(near(detections[0].box.x0, 864.0f, 1.0f), "x maps through the scale");
    check(near(detections[0].box.x1, 1056.0f, 1.0f), "the width scales too");
    // y: (320 - 140 - 32) / (1/3) = 444
    check(near(detections[0].box.y0, 444.0f, 1.0f), "y subtracts the letterbox padding");
  }

  // ---- boxes are clipped to the source extent ------------------------------
  {
    const nitro_onnx::vision::ImageGeometry geometry =
        nitro_onnx::vision::ImageGeometry::fromAffine(100, 100, 100, 100, 1.0f, 1.0f, 0.0f, 0.0f);
    std::vector<float> data(6 * 10, 0.0f);
    putChannelFirst(data, 6, 10, 0, 50.0f, 50.0f, 120.0f, 120.0f, {0.9f, 0.1f});
    const auto detections = detectYolo(viewOf(data, {1, 6, 10}), geometry);
    check(detections.size() == 1, "an overhanging box survives");
    check(near(detections[0].box.x0, 0.0f) && near(detections[0].box.x1, 100.0f),
          "the box is clipped to the source");
  }

  // ---- end-to-end [1, N, 6] output: no second NMS -------------------------
  {
    std::vector<float> rows = {
        // x0, y0, x1, y1, score, classId
        10.0f, 10.0f, 50.0f, 50.0f, 0.9f, 1.0f,
        12.0f, 12.0f, 52.0f, 52.0f, 0.8f, 1.0f,  // overlapping, kept on purpose
        10.0f, 10.0f, 50.0f, 50.0f, 0.2f, 2.0f,  // below threshold
        0.0f, 0.0f, 10.0f, 10.0f, 0.7f, 3.0f,
    };
    DetectionOptions options;
    options.endToEnd = true;
    const auto detections = detectYolo(viewOf(rows, {1, 4, 6}), identity(100, 100), options);
    check(detections.size() == 3, "threshold drops one row, suppression drops none");
    check(detections[0].classId == 1 && near(detections[0].score, 0.9f), "the best row comes first");
  }

  // ---- end-to-end rows are sorted and capped by us, not by the exporter ----
  {
    std::vector<float> rows = {
        // x0, y0, x1, y1, score, classId — deliberately worst first.
        10.0f, 10.0f, 50.0f, 50.0f, 0.30f, 2.0f,
        30.0f, 30.0f, 70.0f, 70.0f, 0.95f, 4.0f,
        50.0f, 50.0f, 90.0f, 90.0f, 0.60f, 1.0f,
    };
    DetectionOptions options;
    options.endToEnd = true;
    options.scoreThreshold = 0.2f;
    const auto detections = detectYolo(viewOf(rows, {1, 3, 6}), identity(100, 100), options);
    check(detections.size() == 3, "all three rows survive the threshold");
    check(detections[0].classId == 4 && near(detections[0].score, 0.95f),
          "an unsorted export is reordered best first");
    check(detections[1].classId == 1 && near(detections[1].score, 0.60f),
          "the middle row follows");
    check(detections[2].classId == 2 && near(detections[2].score, 0.30f),
          "the worst row ends the list");

    // The cap applies after sorting: keeping the first N rows would keep the
    // two worst ones here.
    options.maxDetections = 2;
    const auto capped = detectYolo(viewOf(rows, {1, 3, 6}), identity(100, 100), options);
    check(capped.size() == 2, "maxDetections caps the end-to-end list");
    check(capped[0].classId == 4 && capped[1].classId == 1,
          "the cap keeps the best rows, not the first rows");
  }

  // ---- the cap counts mapped detections, not raw candidates ----------------
  {
    // 1:1 into a 100x100 model with a 6.5px top pad band: model y 1..5 maps to
    // source y -5.5..-1.5, i.e. outside the frame, and clips to nothing.
    const nitro_onnx::vision::ImageGeometry geometry =
        nitro_onnx::vision::ImageGeometry::fromAffine(100, 113, 100, 100, 1.0f, 1.0f, 0.0f, 6.5f);
    std::vector<float> rows = {
        // The best box sits entirely in the padding band.
        20.0f, 1.0f, 60.0f, 5.0f, 0.95f, 7.0f,
        // The runner-up is a real box and must take the single slot.
        20.0f, 40.0f, 60.0f, 80.0f, 0.80f, 7.0f,
    };
    DetectionOptions options;
    options.endToEnd = true;
    options.maxDetections = 1;
    const auto detections = detectYolo(viewOf(rows, {1, 2, 6}), geometry, options);
    check(detections.size() == 1, "a degenerate best box does not consume the only slot");
    check(detections[0].classId == 7 && near(detections[0].score, 0.80f),
          "the first real box fills the slot");
  }

  // ---- the raw cap also counts mapped detections ---------------------------
  {
    // A 6.5px top pad band: model y 1..5 is entirely outside the source frame.
    const nitro_onnx::vision::ImageGeometry geometry =
        nitro_onnx::vision::ImageGeometry::fromAffine(100, 113, 100, 100, 1.0f, 1.0f, 0.0f, 6.5f);
    std::vector<float> data(6 * 8, 0.0f);
    // Best anchor sits in the padding and clips to nothing.
    putChannelFirst(data, 6, 8, 0, 50.0f, 3.0f, 40.0f, 4.0f, {0.95f});
    // Runner-up is a real box and must take the only slot.
    putChannelFirst(data, 6, 8, 1, 50.0f, 60.0f, 40.0f, 40.0f, {0.80f});

    DetectionOptions options;
    options.maxDetections = 1;
    const auto detections = detectYolo(viewOf(data, {1, 6, 8}), geometry, options);
    check(detections.size() == 1, "a raw degenerate best box does not consume the only slot");
    check(near(detections[0].score, 0.80f), "the first real raw box fills the slot");
  }

  // ---- a padding-only box must not suppress a real box -------------------
  {
    // 6.5px top pad: a box ending at model y 6.5 collapses to zero height.
    const nitro_onnx::vision::ImageGeometry geometry =
        nitro_onnx::vision::ImageGeometry::fromAffine(100, 113, 100, 100, 1.0f, 1.0f, 0.0f, 6.5f);
    // The decoder's channel heuristic needs anchors to outnumber channels; the
    // extra zero anchors score below the threshold and change nothing.
    std::vector<float> data(6 * 8, 0.0f);
    // Fully in the padding, but overlaps the real box below at model IoU 0.81.
    putChannelFirst(data, 6, 8, 0, 50.0f, 3.25f, 10.0f, 6.5f, {0.95f});
    // Real box: model y 0..8 clips to source y 0..1.5.
    putChannelFirst(data, 6, 8, 1, 50.0f, 4.0f, 10.0f, 8.0f, {0.80f});

    const auto detections = detectYolo(viewOf(data, {1, 6, 8}), geometry);
    check(detections.size() == 1, "a padding-only box does not suppress the real box");
    check(near(detections[0].score, 0.80f), "the real box is the survivor");
  }

  // ---- NMS runs on clipped source boxes -----------------------------------
  {
    // Both boxes start in the padding, so clipping changes their IoU from 0.50
    // at model scale to 0.26 in source space. NMS follows the boxes the caller
    // receives, so both survive the default 0.45 threshold.
    const nitro_onnx::vision::ImageGeometry geometry =
        nitro_onnx::vision::ImageGeometry::fromAffine(100, 113, 100, 100, 1.0f, 1.0f, 0.0f, 6.5f);
    std::vector<float> data(6 * 8, 0.0f);
    putChannelFirst(data, 6, 8, 0, 50.0f, 5.0f, 10.0f, 10.0f, {0.95f});
    putChannelFirst(data, 6, 8, 1, 50.0f, 10.0f, 10.0f, 20.0f, {0.80f});

    const auto detections = detectYolo(viewOf(data, {1, 6, 8}), geometry);
    check(detections.size() == 2, "NMS uses clipped source IoU, not model-space IoU");
    check(near(detections[0].score, 0.95f) && near(detections[1].score, 0.80f),
          "both clipped boxes remain, best first");
  }

  // ---- rejections ---------------------------------------------------------
  {
    const nitro_onnx::vision::ImageGeometry geometry = identity(100, 100);
    // Equal axes: no defensible channel orientation.
    std::vector<float> square(6 * 6, 0.0f);
    check(throwsCode([&] { detectYolo(viewOf(square, {1, 6, 6}), geometry); },
                     nitro_onnx::models::Error::Code::UnsupportedOutput),
          "an output with equal axes is rejected");
  }
  {
    // Too few channels for any class score.
    std::vector<float> data(4 * 10, 0.0f);
    check(throwsCode([&] { detectYolo(viewOf(data, {1, 4, 10}), identity(100, 100)); },
                     nitro_onnx::models::Error::Code::UnsupportedOutput),
          "four channels carry no classes");
  }
  {
    // Rank 2 is not a detector output.
    std::vector<float> data(6 * 10, 0.0f);
    check(throwsCode([&] { detectYolo(viewOf(data, {6, 10}), identity(100, 100)); },
                     nitro_onnx::models::Error::Code::UnsupportedOutput),
          "a rank-2 output is rejected");
  }
  {
    // Out-of-range IoU threshold is a caller error.
    std::vector<float> data(6 * 10, 0.0f);
    DetectionOptions options;
    options.iouThreshold = 1.5f;
    check(throwsCode(
              [&] { detectYolo(viewOf(data, {1, 6, 10}), identity(100, 100), options); },
              nitro_onnx::models::Error::Code::InvalidArgument),
          "an out-of-range IoU threshold is rejected");
  }
  {
    // A class id beyond int32_t: the float is finite and integral, so only the
    // range check stands between it and an undefined conversion.
    std::vector<float> rows = {
        10.0f, 10.0f, 50.0f, 50.0f, 0.9f, 3.0e9f,
    };
    DetectionOptions options;
    options.endToEnd = true;
    check(throwsCode([&] { detectYolo(viewOf(rows, {1, 1, 6}), identity(100, 100), options); },
                     nitro_onnx::models::Error::Code::UnsupportedOutput),
          "a class id outside int32_t is rejected");
  }
  {
    // The exact float above the bound: 2^31 is representable (float rounds
    // INT32_MAX up to it), so a float-typed bound would let this through.
    std::vector<float> rows = {
        10.0f, 10.0f, 50.0f, 50.0f, 0.9f, 2147483648.0f,
    };
    DetectionOptions options;
    options.endToEnd = true;
    check(throwsCode([&] { detectYolo(viewOf(rows, {1, 1, 6}), identity(100, 100), options); },
                     nitro_onnx::models::Error::Code::UnsupportedOutput),
          "class id 2^31 is rejected");
  }
  {
    // Non-finite class score in a raw output.
    std::vector<float> data(6 * 10, 0.0f);
    putChannelFirst(data, 6, 10, 0, 10.0f, 10.0f, 4.0f, 4.0f, {std::nanf(""), 0.0f});
    check(throwsCode([&] { detectYolo(viewOf(data, {1, 6, 10}), identity(100, 100)); },
                     nitro_onnx::models::Error::Code::UnsupportedOutput),
          "a non-finite class score is rejected");
  }

  // ---- class filter runs before the cap, not after it ----------------------
  {
    // 300 anchors of class 0 at 0.9, one of class 5 also at 0.9, maxDetections
    // 300. A post-cap filter would come back empty, which is exactly what a
    // user asking for class 5 must not get.
    // Six classes, so class 5 exists in the output.
    constexpr std::int64_t channels = 4 + 6;
    constexpr std::int64_t anchors = 301;
    std::vector<float> data(static_cast<std::size_t>(channels) * anchors, 0.0f);
    const std::vector<float> highClassZero = {0.9f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const std::vector<float> highClassFive = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.9f};
    for (std::int64_t anchor = 0; anchor < 300; ++anchor) {
      // Inside the 400x400 source, and far enough apart not to suppress each
      // other: the point is the cap, not NMS.
      putChannelFirst(data, channels, anchors, anchor, 10.0f + static_cast<float>(anchor) * 1.2f,
                      10.0f, 1.0f, 1.0f, highClassZero);
    }
    putChannelFirst(data, channels, anchors, 300, 200.0f, 200.0f, 20.0f, 20.0f, highClassFive);

    DetectionOptions options;
    options.maxDetections = 300;
    options.classes = {5};
    const auto detections = detectYolo(viewOf(data, {1, channels, anchors}), identity(400, 400),
                                       options);
    check(detections.size() == 1, "the requested class survives the cap");
    check(detections[0].classId == 5, "the surviving box keeps its class");

    // Without a filter the cap behaves as before: 300 class-0 boxes fill it.
    options.classes.clear();
    const auto all = detectYolo(viewOf(data, {1, channels, anchors}), identity(400, 400), options);
    check(all.size() == 300, "an unfiltered decode still caps at maxDetections");
  }

  // ---- the filter is a whitelist, it never re-labels an anchor ------------
  {
    // One anchor whose strongest class is 0 at 0.9 and whose class 5 scores
    // 0.4. Asking for class 5 must produce nothing: the model said class 0.
    // The anchor axis has to stay the longer one for the channel heuristic.
    constexpr std::int64_t channels = 4 + 6;
    constexpr std::int64_t anchors = 32;
    std::vector<float> data(static_cast<std::size_t>(channels) * anchors, 0.0f);
    putChannelFirst(data, channels, anchors, 0, 20.0f, 20.0f, 10.0f, 10.0f,
                    {0.9f, 0.0f, 0.0f, 0.0f, 0.0f, 0.4f});

    DetectionOptions options;
    options.classes = {5};
    const auto detections = detectYolo(viewOf(data, {1, channels, anchors}), identity(100, 100),
                                       options);
    check(detections.empty(), "a weaker requested class does not rescue the anchor");

    options.classes = {0};
    const auto zeros = detectYolo(viewOf(data, {1, channels, anchors}), identity(100, 100), options);
    check(zeros.size() == 1 && zeros[0].classId == 0 && near(zeros[0].score, 0.9f),
          "the model's own class still comes through with its own score");
  }

  // ---- the end-to-end path filters rows before its cap ---------------------
  {
    std::vector<float> rows;
    for (int row = 0; row < 4; ++row) {
      const float x = 10.0f + static_cast<float>(row) * 10.0f;
      // Highest scores belong to class 1; class 4 has the worst one.
      rows.insert(rows.end(), {x, 10.0f, x + 20.0f, 40.0f, 0.9f - 0.1f * static_cast<float>(row),
                               1.0f});
    }
    rows.insert(rows.end(), {60.0f, 10.0f, 80.0f, 40.0f, 0.3f, 4.0f});

    DetectionOptions options;
    options.endToEnd = true;
    options.maxDetections = 1;
    options.classes = {4};
    const auto detections = detectYolo(viewOf(rows, {1, 5, 6}), identity(100, 100), options);
    check(detections.size() == 1, "the only requested row fills the single slot");
    check(detections[0].classId == 4, "the filter ran before the cap");
  }

  // ---- a box found on a turned tensor comes back in buffer pixels ----------
  {
    // The upright box is (80,80)-(120,120) on a 400 square source. Each quarter
    // turn moves that box around, and undoing the turn has to land on the same
    // pixels again: the scores were the reason for turning, the coordinates are
    // the contract that must survive it.
    constexpr std::int64_t channels = 6;
    // The anchor axis has to stay the longer one for the layout sniffing.
    constexpr std::int64_t anchors = 40;
    struct Case {
      std::int32_t quarters;
      float cx;
      float cy;
    };
    // 90 clockwise put the box at (280,80)-(320,120); 180 at (280,280); 270 at
    // (80,280).
    const Case cases[] = {{1, 300.0f, 100.0f}, {2, 300.0f, 300.0f}, {3, 100.0f, 300.0f}};
    for (const Case& item : cases) {
      std::vector<float> data(static_cast<std::size_t>(channels) * anchors, 0.0f);
      putChannelFirst(data, channels, anchors, 0, item.cx, item.cy, 40.0f, 40.0f, {0.9f, 0.1f});
      DetectionOptions options;
      options.tensorQuarters = item.quarters;
      const auto detections =
          detectYolo(viewOf(data, {1, channels, anchors}), identity(400, 400), options);
      check(detections.size() == 1, "a turned tensor still yields the one detection");
      check(near(detections[0].box.x0, 80.0f) && near(detections[0].box.y0, 80.0f) &&
                near(detections[0].box.x1, 120.0f) && near(detections[0].box.y1, 120.0f),
            "the inverse turn restores the upright box");
    }
  }

  if (failures == 0) {
    std::printf("models detection tests passed\n");
  }
  return failures == 0 ? 0 : 1;
}
