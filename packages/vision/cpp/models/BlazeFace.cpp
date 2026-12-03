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

// Short-range SSD anchors: one 16x16 layer with two anchors, then three 8x8
// layers with two anchors each. Anchor size is fixed at one input pixel, so only
// the centres differ between the three 16-stride layers.
std::vector<vision::PointF> anchorCenters() {
  std::vector<vision::PointF> centers;
  centers.reserve(kAnchors);
  const auto append = [&centers](std::int32_t grid) {
    const float step = static_cast<float>(kInput) / static_cast<float>(grid);
    for (std::int32_t y = 0; y < grid; ++y) {
      for (std::int32_t x = 0; x < grid; ++x) {
        const float cx = (static_cast<float>(x) + 0.5f) * step;
        const float cy = (static_cast<float>(y) + 0.5f) * step;
        centers.push_back({cx, cy});
        centers.push_back({cx, cy});
      }
    }
  };
  append(16);
  append(8);
  append(8);
  append(8);
  return centers;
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

  constexpr std::array<const char*, kKeypoints> names = {
      "left_eye", "right_eye", "nose", "mouth", "left_ear", "right_ear"};

  std::vector<Detection> candidates;
  for (std::int32_t i = 0; i < kAnchors; ++i) {
    const float score = scoreData[static_cast<std::size_t>(i) * scoreStride];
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
  std::vector<Detection> kept;
  kept.reserve(candidates.size());
  for (Detection& candidate : candidates) {
    bool suppressed = false;
    for (const Detection& other : kept) {
      if (iou(candidate.box, other.box) > options.iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (suppressed) {
      continue;
    }
    kept.push_back(std::move(candidate));
    if (static_cast<std::int32_t>(kept.size()) >= options.maxDetections) {
      break;
    }
  }
  return kept;
}

}  // namespace nitro_onnx::models
