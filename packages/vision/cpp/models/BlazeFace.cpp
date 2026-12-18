#include "nitro_onnx/models/blazeface.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::models {

namespace {

constexpr std::int32_t kInput = 128;
constexpr std::int32_t kAnchors = 896;
constexpr int kKeypoints = 6;

std::string shapeString(const std::vector<std::int64_t>& shape);

void validate(const core::TensorView& regressors, const core::TensorView& classificators) {
  std::string why;
  if (!regressors.validate(why)) {
    throw Error(Error::Code::InvalidArgument, "detectBlazeFace: regressors: " + why);
  }
  if (!classificators.validate(why)) {
    throw Error(Error::Code::InvalidArgument, "detectBlazeFace: classificators: " + why);
  }
  if (regressors.dtype != core::DType::Float32 || classificators.dtype != core::DType::Float32) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectBlazeFace: only Float32 outputs are decoded");
  }
  const auto rank2or3 = [](const core::TensorView& view) {
    return (view.shape.size() == 2 && view.shape[0] == 1) ||
           (view.shape.size() == 3 && view.shape[0] == 1 && view.shape[2] == 1);
  };
  if (rank2or3(regressors)) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectBlazeFace: regressors should be [1, N, 16]");
  }
  const std::vector<std::int64_t>& rshape = regressors.shape;
  const std::int64_t anchors = rshape.size() == 3 ? rshape[1] : rshape[0];
  const std::int64_t stride = rshape.size() == 3 ? rshape[2] : rshape[1];
  if (anchors != kAnchors || stride != 4 + kKeypoints * 2) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectBlazeFace: expected [1, 896, 16], got " + shapeString(rshape));
  }
  const std::vector<std::int64_t>& cshape = classificators.shape;
  const std::int64_t cAnchors = cshape.size() == 3 ? cshape[1] : cshape[0];
  if (cAnchors != kAnchors) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectBlazeFace: classificator anchor count disagrees with regressors");
  }
}

std::string shapeString(const std::vector<std::int64_t>& shape) {
  std::string result = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) {
      result += ", ";
    }
    result += std::to_string(shape[i]);
  }
  return result + "]";
}

// Short-range SSD anchors: one 16x16 grid with two anchors per cell (512),
// then a single 8x8 grid with six anchors per cell (384). Anchor size is fixed
// at one input pixel, so the anchors of a cell share its centre.
std::vector<vision::PointF> anchorCenters() {
  std::vector<vision::PointF> centers;
  centers.reserve(kAnchors);
  const auto append = [&centers](std::int32_t grid, std::int32_t anchorsPerCell) {
    const float step = static_cast<float>(kInput) / static_cast<float>(grid);
    for (std::int32_t y = 0; y < grid; ++y) {
      for (std::int32_t x = 0; x < grid; ++x) {
        const float cx = (static_cast<float>(x) + 0.5f) * step;
        const float cy = (static_cast<float>(y) + 0.5f) * step;
        for (std::int32_t a = 0; a < anchorsPerCell; ++a) {
          centers.push_back({cx, cy});
        }
      }
    }
  };
  append(16, 2);
  append(8, 6);
  return centers;
}

float iou(const vision::BoxF& a, const vision::BoxF& b);

// One face fires on anchors a couple of stride steps apart, and those boxes can
// overlap less than half while still being the same face: adjacent cells at the
// same scale produce centres one anchor apart with identical offsets. IoU alone
// keeps them, so a candidate also counts as a duplicate when its centre sits
// within four fifths of the better box's size — the unit that scales with how
// large the face is on screen. Two real faces side by side stay further apart.
bool duplicates(const vision::BoxF& candidate, const vision::BoxF& better, float iouThreshold) {
  if (iou(candidate, better) > iouThreshold) {
    return true;
  }
  const float limit = 0.8f * std::max(better.x1 - better.x0, better.y1 - better.y0);
  const float dx = (candidate.x0 + candidate.x1) * 0.5f - (better.x0 + better.x1) * 0.5f;
  const float dy = (candidate.y0 + candidate.y1) * 0.5f - (better.y0 + better.y1) * 0.5f;
  return dx * dx + dy * dy < limit * limit;
}

float iou(const vision::BoxF& a, const vision::BoxF& b) {
  const float x0 = std::max(a.x0, b.x0);
  const float y0 = std::max(a.y0, b.y0);
  const float x1 = std::min(a.x1, b.x1);
  const float y1 = std::min(a.y1, b.y1);
  if (x1 <= x0 || y1 <= y0) {
    return 0.0f;
  }
  const float intersection = (x1 - x0) * (y1 - y0);
  const float areaA = std::max(0.0f, a.x1 - a.x0) * std::max(0.0f, a.y1 - a.y0);
  const float areaB = std::max(0.0f, b.x1 - b.x0) * std::max(0.0f, b.y1 - b.y0);
  return intersection / (areaA + areaB - intersection);
}

}  // namespace

std::vector<vision::PointF> blazeFaceAnchorCentersForTesting() {
  return anchorCenters();
}

std::vector<Detection> detectBlazeFace(const core::TensorView& regressors,
                                       const core::TensorView& classificators,
                                       const vision::ImageGeometry& geometry,
                                       const BlazeFaceOptions& options) {
  validate(regressors, classificators);
  if (!(options.scoreThreshold >= 0.0f && options.scoreThreshold <= 1.0f) ||
      !std::isfinite(options.scoreThreshold)) {
    throw Error(Error::Code::InvalidArgument,
                "detectBlazeFace: scoreThreshold must be finite and within 0..1");
  }
  if (!(options.iouThreshold >= 0.0f && options.iouThreshold <= 1.0f) ||
      !std::isfinite(options.iouThreshold)) {
    throw Error(Error::Code::InvalidArgument,
                "detectBlazeFace: iouThreshold must be finite and within 0..1");
  }
  if (options.maxDetections <= 0) {
    throw Error(Error::Code::InvalidArgument, "detectBlazeFace: maxDetections must be positive");
  }

  const std::vector<vision::PointF> anchors = anchorCenters();
  const float* reg = static_cast<const float*>(regressors.data);
  const std::int64_t regStride = 16;
  const float* scoreData = static_cast<const float*>(classificators.data);
  const std::int64_t scoreStride = 1;

  // MediaPipe BlazeFace landmark order: right eye, left eye, nose tip, mouth
  // center, right ear tragion, left ear tragion (subject's perspective, matching
  // the MoveNet left/right convention in this package).
  constexpr std::array<const char*, kKeypoints> names = {
      "right_eye", "left_eye", "nose", "mouth", "right_ear", "left_ear"};

  // The head's output semantics are declared up front, not inferred from the
  // current frame: a logit head that happens to stay within 0..1 on a poor-input
  // image would otherwise be read as a probability and filtered by the wrong
  // threshold. Auto retains the legacy max>1 heuristic for unknown exports.
  const bool applySigmoid = [&] {
    switch (options.activation) {
      case BlazeFaceScoreActivation::Sigmoid:
        return true;
      case BlazeFaceScoreActivation::Identity:
        return false;
      case BlazeFaceScoreActivation::Auto: {
        float scoreMax = -std::numeric_limits<float>::infinity();
        for (std::int32_t i = 0; i < kAnchors; ++i) {
          const float raw = scoreData[static_cast<std::size_t>(i) * scoreStride];
          if (std::isfinite(raw) && raw > scoreMax) {
            scoreMax = raw;
          }
        }
        return scoreMax > 1.0f;
      }
    }
    return true;
  }();

  std::vector<Detection> candidates;
  for (std::int32_t i = 0; i < kAnchors; ++i) {
    const float rawScore = scoreData[static_cast<std::size_t>(i) * scoreStride];
    const float score = applySigmoid ? 1.0f / (1.0f + std::exp(-rawScore)) : rawScore;
    if (!std::isfinite(score) || score < options.scoreThreshold) {
      continue;
    }
    const float* row = reg + static_cast<std::size_t>(i) * regStride;
    const vision::PointF anchor = anchors[static_cast<std::size_t>(i)];
    // The regressor head emits input-pixel deltas against a fixed-size anchor;
    // MediaPipe's normalized formula (raw/128 + normalized anchor, then scaled
    // by 128) reduces to anchor + raw once the anchor is already in pixels.
    const float xCenter = anchor.x + row[0];
    const float yCenter = anchor.y + row[1];
    const float width = row[2];
    const float height = row[3];
    if (!(width > 0.0f) || !(height > 0.0f)) {
      continue;
    }

    vision::BoxF box{xCenter - width * 0.5f, yCenter - height * 0.5f,
                     xCenter + width * 0.5f, yCenter + height * 0.5f};
    box = geometry.mapBoxToSource(box);
    box.x0 = std::clamp(box.x0, 0.0f, static_cast<float>(geometry.sourceWidth()));
    box.y0 = std::clamp(box.y0, 0.0f, static_cast<float>(geometry.sourceHeight()));
    box.x1 = std::clamp(box.x1, 0.0f, static_cast<float>(geometry.sourceWidth()));
    box.y1 = std::clamp(box.y1, 0.0f, static_cast<float>(geometry.sourceHeight()));
    if (!(box.x1 > box.x0) || !(box.y1 > box.y0)) {
      continue;
    }

    Detection detection;
    detection.classId = 0;
    detection.score = score;
    detection.box = box;
    std::vector<Keypoint> points;
    points.reserve(kKeypoints);
    for (int k = 0; k < kKeypoints; ++k) {
      vision::PointF point{anchor.x + row[4 + k * 2], anchor.y + row[5 + k * 2]};
      point = geometry.mapPointToSource(point);
      points.push_back({point, 1.0f, names[k]});
    }
    detection.keypoints = std::move(points);
    candidates.push_back(std::move(detection));
  }

  std::sort(candidates.begin(), candidates.end(), [](const Detection& a, const Detection& b) {
    return a.score > b.score;
  });
  // Weighted non-max suppression, the way MediaPipe's own face detector does it.
  // One face fires on several neighbouring anchors, and those boxes sit a few
  // pixels apart: their IoU stays under any useful threshold, so greedy NMS
  // returns three or four boxes over one face. Overlapping candidates are instead
  // averaged by score into a single box, which keeps two faces two detections
  // while collapsing one face to one.
  std::vector<bool> merged(candidates.size(), false);
  std::vector<Detection> kept;
  kept.reserve(candidates.size());
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (merged[i]) {
      continue;
    }
    merged[i] = true;
    std::vector<std::size_t> group{i};
    for (std::size_t j = i + 1; j < candidates.size(); ++j) {
      if (merged[j]) {
        continue;
      }
      if (duplicates(candidates[j].box, candidates[i].box, options.iouThreshold)) {
        merged[j] = true;
        group.push_back(j);
      }
    }
    Detection mergedDetection = candidates[i];
    if (group.size() > 1) {
      float weight = 0.0f;
      for (const std::size_t index : group) {
        weight += candidates[index].score;
      }
      if (weight > 0.0f) {
        float x0 = 0.0f;
        float y0 = 0.0f;
        float x1 = 0.0f;
        float y1 = 0.0f;
        const std::size_t landmarkCount =
            mergedDetection.keypoints.has_value() ? mergedDetection.keypoints->size() : 0;
        std::vector<vision::PointF> points(landmarkCount, vision::PointF{0.0f, 0.0f});
        const std::size_t pointCount = points.size();
        for (const std::size_t index : group) {
          const Detection& member = candidates[index];
          // The group's own best score stays the reported one: summing would
          // push a single face above 1.0 and read as a stronger hit than it is.
          x0 += member.box.x0 * member.score;
          y0 += member.box.y0 * member.score;
          x1 += member.box.x1 * member.score;
          y1 += member.box.y1 * member.score;
          const std::size_t memberCount =
              member.keypoints.has_value() ? member.keypoints->size() : 0;
          for (std::size_t k = 0; k < pointCount && k < memberCount; ++k) {
            points[k].x += member.keypoints->at(k).point.x * member.score;
            points[k].y += member.keypoints->at(k).point.y * member.score;
          }
        }
        mergedDetection.box = {x0 / weight, y0 / weight, x1 / weight, y1 / weight};
        for (std::size_t k = 0; k < landmarkCount; ++k) {
          mergedDetection.keypoints->at(k).point = {points[k].x / weight, points[k].y / weight};
        }
      }
    }
    kept.push_back(std::move(mergedDetection));
    if (static_cast<std::int32_t>(kept.size()) >= options.maxDetections) {
      break;
    }
  }
  return kept;
}

}  // namespace nitro_onnx::models
