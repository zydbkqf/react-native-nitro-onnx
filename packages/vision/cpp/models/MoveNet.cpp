#include "nitro_onnx/models/movenet.hpp"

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

constexpr int kKeypoints = 17;

constexpr std::array<const char*, kKeypoints> kNames = {
    "nose",           "left_eye",       "right_eye",      "left_ear",
    "right_ear",      "left_shoulder",  "right_shoulder", "left_elbow",
    "right_elbow",    "left_wrist",     "right_wrist",    "left_hip",
    "right_hip",      "left_knee",      "right_knee",     "left_ankle",
    "right_ankle",
};

void validate(const core::TensorView& output) {
  std::string why;
  if (!output.validate(why)) {
    throw Error(Error::Code::InvalidArgument, "detectMoveNet: " + why);
  }
  if (output.dtype != core::DType::Float32) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectMoveNet: only Float32 heatmap output is decoded");
  }
  const std::vector<std::int64_t>& shape = output.shape;
  const bool four = shape.size() == 4 && shape[0] == 1 && shape[1] == 1;
  const bool three = shape.size() == 3 && shape[0] == 1;
  if (!four && !three) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectMoveNet: expected [1, 1, 17, 3] or [1, 17, 3], got rank " +
                    std::to_string(shape.size()));
  }
  const std::int64_t points = shape[shape.size() - 2];
  const std::int64_t stride = shape[shape.size() - 1];
  if (points != kKeypoints || stride < 3) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectMoveNet: expected 17 keypoints with at least 3 values each");
  }
}

}  // namespace

std::vector<Detection> detectMoveNet(const core::TensorView& output,
                                     const vision::ImageGeometry& geometry,
                                     const MoveNetOptions& options) {
  validate(output);
  if (!std::isfinite(options.keypointThreshold) || options.keypointThreshold < 0.0f ||
      options.keypointThreshold > 1.0f) {
    throw Error(Error::Code::InvalidArgument,
                "detectMoveNet: keypointThreshold must be finite and within 0..1");
  }
  if (!std::isfinite(options.personThreshold) || options.personThreshold < 0.0f ||
      options.personThreshold > 1.0f) {
    throw Error(Error::Code::InvalidArgument,
                "detectMoveNet: personThreshold must be finite and within 0..1");
  }

  const float* data = static_cast<const float*>(output.data);
  const std::int64_t stride = output.shape[output.shape.size() - 1];
  const float modelWidth = static_cast<float>(geometry.outputWidth());
  const float modelHeight = static_cast<float>(geometry.outputHeight());

  Detection person;
  person.classId = 0;
  std::vector<Keypoint> points;
  points.reserve(kKeypoints);
  float scoreSum = 0.0f;
  float minX = std::numeric_limits<float>::infinity();
  float minY = std::numeric_limits<float>::infinity();
  float maxX = -std::numeric_limits<float>::infinity();
  float maxY = -std::numeric_limits<float>::infinity();
  std::int32_t visible = 0;

  for (int i = 0; i < kKeypoints; ++i) {
    const float* row = data + static_cast<std::size_t>(i) * static_cast<std::size_t>(stride);
    const float y = row[0];
    const float x = row[1];
    const float score = row[2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(score)) {
      throw Error(Error::Code::UnsupportedOutput,
                  "detectMoveNet: output carries a non-finite value");
    }
    vision::PointF point = options.normalized
                               ? vision::PointF{x * modelWidth, y * modelHeight}
                               : vision::PointF{x, y};
    point = geometry.mapPointToSource(point);
    points.push_back({point, score, kNames[static_cast<std::size_t>(i)]});
    scoreSum += std::clamp(score, 0.0f, 1.0f);
    if (score >= options.keypointThreshold) {
      minX = std::min(minX, point.x);
      minY = std::min(minY, point.y);
      maxX = std::max(maxX, point.x);
      maxY = std::max(maxY, point.y);
      ++visible;
    }
  }

  const float meanScore = scoreSum / static_cast<float>(kKeypoints);
  if (meanScore < options.personThreshold || visible < 2) {
    return {};
  }
  if (!(maxX > minX) || !(maxY > minY)) {
    minX -= 1.0f;
    minY -= 1.0f;
    maxX += 1.0f;
    maxY += 1.0f;
  }
  person.score = meanScore;
  person.box = {std::clamp(minX, 0.0f, static_cast<float>(geometry.sourceWidth())),
                std::clamp(minY, 0.0f, static_cast<float>(geometry.sourceHeight())),
                std::clamp(maxX, 0.0f, static_cast<float>(geometry.sourceWidth())),
                std::clamp(maxY, 0.0f, static_cast<float>(geometry.sourceHeight()))};
  person.keypoints = std::move(points);
  return {person};
}

}  // namespace nitro_onnx::models
