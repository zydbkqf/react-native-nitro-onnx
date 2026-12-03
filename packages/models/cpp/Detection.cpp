#include "nitro_onnx/models/detection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::models {

namespace {

// Candidate in model-input space, before any geometry mapping or suppression.
struct Candidate {
  float score = 0.0f;
  std::int32_t classId = 0;
  vision::BoxF box;  // xyxy in model input coordinates
};

float iou(const vision::BoxF& a, const vision::BoxF& b) {
  const float width = std::min(a.x1, b.x1) - std::max(a.x0, b.x0);
  const float height = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
  if (width <= 0.0f || height <= 0.0f) {
    return 0.0f;
  }
  const float intersection = width * height;
  const float areaA = (a.x1 - a.x0) * (a.y1 - a.y0);
  const float areaB = (b.x1 - b.x0) * (b.y1 - b.y0);
  const float unionArea = areaA + areaB - intersection;
  return unionArea > 0.0f ? intersection / unionArea : 0.0f;
}

// Greedy per class: a box is dropped when it overlaps a kept box of the same
// class above the threshold. Per class, because two objects of different classes
// on top of each other is a real scene, not a duplicate.
std::vector<Candidate> suppress(std::vector<Candidate> candidates, float iouThreshold,
                                std::int32_t maxDetections) {
  std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
    return a.score > b.score;
  });

  std::vector<Candidate> kept;
  kept.reserve(candidates.size());
  for (const Candidate& candidate : candidates) {
    bool overlapped = false;
    for (const Candidate& survivor : kept) {
      if (survivor.classId == candidate.classId && iou(survivor.box, candidate.box) > iouThreshold) {
        overlapped = true;
        break;
      }
    }
    if (overlapped) {
      continue;
    }
    kept.push_back(candidate);
    if (static_cast<std::int32_t>(kept.size()) >= maxDetections) {
      break;
    }
  }
  return kept;
}

vision::BoxF clipToSource(const vision::BoxF& box, const vision::ImageGeometry& geometry) {
  const float width = static_cast<float>(geometry.sourceWidth());
  const float height = static_cast<float>(geometry.sourceHeight());
  vision::BoxF clipped{
      std::clamp(box.x0, 0.0f, width),
      std::clamp(box.y0, 0.0f, height),
      std::clamp(box.x1, 0.0f, width),
      std::clamp(box.y1, 0.0f, height),
  };
  return clipped;
}

// `limit` counts detections that survive mapping, not input candidates: a box that
// collapses inside the letterbox padding is not a detection and must not eat
// someone else's slot.
std::vector<Detection> toDetections(std::vector<Candidate> candidates,
                                    const vision::ImageGeometry& geometry, std::size_t limit) {
  std::vector<Detection> detections;
  detections.reserve(std::min(candidates.size(), limit));
  for (const Candidate& candidate : candidates) {
    if (detections.size() >= limit) {
      break;
    }
    const vision::BoxF mapped = clipToSource(geometry.mapBoxToSource(candidate.box), geometry);
    // Mapping through a letterbox can only shrink a box, but a degenerate one
    // after clipping is not a detection and would confuse every consumer.
    if (!(mapped.x1 > mapped.x0) || !(mapped.y1 > mapped.y0)) {
      continue;
    }
    Detection detection;
    detection.classId = candidate.classId;
    detection.score = candidate.score;
    detection.box = mapped;
    detections.push_back(detection);
  }
  return detections;
}

void validateOptions(const DetectionOptions& options) {
  if (!(options.scoreThreshold >= 0.0f && options.scoreThreshold <= 1.0f)) {
    throw Error(Error::Code::InvalidArgument, "detectYolo: scoreThreshold must be within 0..1");
  }
  if (!(options.iouThreshold >= 0.0f && options.iouThreshold <= 1.0f)) {
    throw Error(Error::Code::InvalidArgument, "detectYolo: iouThreshold must be within 0..1");
  }
  if (options.maxDetections <= 0) {
    throw Error(Error::Code::InvalidArgument, "detectYolo: maxDetections must be positive");
  }
}

void validateOutput(const core::TensorView& output) {
  std::string why;
  if (!output.validate(why)) {
    throw Error(Error::Code::InvalidArgument, "detectYolo: " + why);
  }
  if (output.dtype != core::DType::Float32) {
    throw Error(Error::Code::UnsupportedOutput, "detectYolo: only Float32 outputs are decoded");
  }
  if (output.shape.size() != 3) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectYolo: expected a rank-3 output, got rank " + std::to_string(output.shape.size()));
  }
  if (output.shape[0] != 1) {
    throw Error(Error::Code::UnsupportedOutput, "detectYolo: only batch 1 is decoded");
  }
  if (output.shape[1] <= 0 || output.shape[2] <= 0) {
    throw Error(Error::Code::InvalidArgument, "detectYolo: an output axis is empty");
  }
}

// [1, N, 6]: x0, y0, x1, y1, score, classId — the graph's final detections.
// NMS-free heads such as YOLOv10 emit exactly this; "final" is the contract, not
// "ran NMS inside", so nothing here re-suppresses.
std::vector<Detection> decodeEndToEnd(const core::TensorView& output,
                                      const vision::ImageGeometry& geometry,
                                      const DetectionOptions& options) {
  const std::vector<std::int64_t>& shape = output.shape;
  if (shape[2] != 6) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectYolo: an end-to-end output must be [1, N, 6], got last axis " +
                    std::to_string(shape[2]));
  }

  const float* data = static_cast<const float*>(output.data);
  std::vector<Candidate> candidates;
  for (std::int64_t row = 0; row < shape[1]; ++row) {
    const float* values = data + static_cast<std::size_t>(row) * 6;
    const float score = values[4];
    if (!std::isfinite(score) || score < options.scoreThreshold) {
      continue;
    }
    const float classIdFloat = values[5];
    // Upper bound included: a finite float outside int32_t converts with
    // undefined behaviour, which on arm64 silently saturates and would hand a
    // plausible-looking class id to every consumer downstream. The comparison
    // goes through double because INT32_MAX rounds up to 2147483648.0f as a
    // float, so 2147483648.0f itself would slip past a float-typed bound.
    if (!std::isfinite(classIdFloat) || classIdFloat < 0.0f ||
        static_cast<double>(classIdFloat) >
            static_cast<double>(std::numeric_limits<std::int32_t>::max()) ||
        classIdFloat != std::trunc(classIdFloat)) {
      throw Error(Error::Code::UnsupportedOutput,
                  "detectYolo: an end-to-end row carries an invalid class id");
    }
    if (!std::isfinite(values[0]) || !std::isfinite(values[1]) || !std::isfinite(values[2]) ||
        !std::isfinite(values[3])) {
      throw Error(Error::Code::UnsupportedOutput,
                  "detectYolo: an end-to-end row carries a non-finite box");
    }
    Candidate candidate;
    candidate.score = score;
    candidate.classId = static_cast<std::int32_t>(classIdFloat);
    candidate.box = {values[0], values[1], values[2], values[3]};
    if (!(candidate.box.x1 > candidate.box.x0) || !(candidate.box.y1 > candidate.box.y0)) {
      continue;
    }
    candidates.push_back(candidate);
  }
  // No suppression, but still a sort and a cap: exporters are free to emit rows
  // in any order (YOLOv10 happens to sort by score, other NMS-free heads do not),
  // and the public contract says best first, so it is the decoder's promise to
  // keep rather than the exporter's.
  std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
    return a.score > b.score;
  });
  // The cap applies to mapped, non-degenerate detections: capping the candidate
  // list first would let a high-scoring box in the padding band consume the only
  // slot and leave the caller with nothing.
  return toDetections(std::move(candidates), geometry,
                      static_cast<std::size_t>(options.maxDetections));
}

std::vector<Detection> decodeRaw(const core::TensorView& output,
                                 const vision::ImageGeometry& geometry,
                                 const DetectionOptions& options) {
  const std::vector<std::int64_t>& shape = output.shape;
  const std::int64_t first = shape[1];
  const std::int64_t second = shape[2];
  if (first == second) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectYolo: both output axes are " + std::to_string(first) +
                    ", so the channel axis cannot be told apart");
  }

  // Heuristic, and only a heuristic: the smaller axis is taken as the channel
  // axis. That holds whenever anchors outnumber channels (84 vs 8400 at 640
  // input, either export direction) and breaks below that — a 32x32 input has
  // ~21 anchors, so [1, 84, 21] would be read backwards. Refusing to guess on
  // equal axes is the one case the heuristic can detect itself; the rest is
  // documented, not silently assumed.
  const bool channelFirst = first < second;
  const std::int64_t channels = channelFirst ? first : second;
  const std::int64_t anchors = channelFirst ? second : first;
  if (channels < 5) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectYolo: an output with " + std::to_string(channels) +
                    " channels carries no class scores");
  }
  const std::int64_t classes = channels - 4;

  const float* data = static_cast<const float*>(output.data);
  auto valueAt = [&](std::int64_t channel, std::int64_t anchor) {
    return channelFirst ? data[static_cast<std::size_t>(channel) * static_cast<std::size_t>(anchors) +
                                static_cast<std::size_t>(anchor)]
                        : data[static_cast<std::size_t>(anchor) * static_cast<std::size_t>(channels) +
                                   static_cast<std::size_t>(channel)];
  };

  std::vector<Candidate> candidates;
  for (std::int64_t anchor = 0; anchor < anchors; ++anchor) {
    std::int64_t bestClass = -1;
    float bestScore = -std::numeric_limits<float>::infinity();
    for (std::int64_t c = 0; c < classes; ++c) {
      const float score = valueAt(4 + c, anchor);
      if (!std::isfinite(score)) {
        throw Error(Error::Code::UnsupportedOutput,
                    "detectYolo: the output carries a non-finite class score");
      }
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestClass < 0 || bestScore < options.scoreThreshold) {
      continue;
    }

    const float centreX = valueAt(0, anchor);
    const float centreY = valueAt(1, anchor);
    const float width = valueAt(2, anchor);
    const float height = valueAt(3, anchor);
    if (!std::isfinite(centreX) || !std::isfinite(centreY) || !std::isfinite(width) ||
        !std::isfinite(height)) {
      throw Error(Error::Code::UnsupportedOutput, "detectYolo: the output carries a non-finite box");
    }
    if (width <= 0.0f || height <= 0.0f) {
      continue;
    }

    Candidate candidate;
    candidate.score = bestScore;
    candidate.classId = static_cast<std::int32_t>(bestClass);
    candidate.box = {centreX - width * 0.5f, centreY - height * 0.5f, centreX + width * 0.5f,
                     centreY + height * 0.5f};
    candidates.push_back(candidate);
  }

  const std::vector<Candidate> kept = suppress(std::move(candidates), options.iouThreshold,
                                               options.maxDetections);
  // suppress() already stopped at maxDetections, so the limit here only keeps the
  // two paths sharing one mapping stage; making the raw cap skip degenerate boxes
  // as well would mean moving suppression after mapping and is left for the next
  // change.
  return toDetections(std::move(kept), geometry,
                      static_cast<std::size_t>(options.maxDetections));
}

}  // namespace

std::vector<Detection> detectYolo(const core::TensorView& output,
                                  const vision::ImageGeometry& geometry,
                                  const DetectionOptions& options) {
  validateOptions(options);
  validateOutput(output);
  if (options.endToEnd) {
    return decodeEndToEnd(output, geometry, options);
  }
  return decodeRaw(output, geometry, options);
}

}  // namespace nitro_onnx::models
