#include "nitro_onnx/models/detection.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::models {

namespace {

// Candidate in model-input coordinates until mapToSource(), then in clipped
// source coordinates. Suppression always runs on the latter.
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

// Greedy per class on already mapped, clipped boxes: a box is dropped when it
// overlaps a kept box of the same class above the threshold. Per class, because
// two objects of different classes on top of each other is a real scene, not a
// duplicate. Suppression in source space means a box that only exists inside the
// letterbox padding cannot suppress a real detection; IoU is measured on the
// boxes the caller actually receives. No cap here: the limit is applied after
// suppression.
std::vector<Candidate> suppress(std::vector<Candidate> candidates, float iouThreshold) {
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

// A box found on a tensor that was turned to stand upright is in that turn's
// coordinates. Undoing the turn here keeps geometry the plain scale+translation
// it is documented to be: the alternative was teaching the sampler to rotate a
// YUV frame, which a camera buffer cannot do without a chroma-aware copy.
vision::BoxF unrotateBox(const vision::BoxF& box, std::int32_t quarters, float width,
                         float height) {
  const float x0 = box.x0;
  const float y0 = box.y0;
  const float x1 = box.x1;
  const float y1 = box.y1;
  switch (quarters) {
    case 1:
      // A 90 degree turn put (x, y) at (height - y, x).
      return vision::BoxF{std::min(y0, y1), height - std::max(x0, x1), std::max(y0, y1),
                          height - std::min(x0, x1)};
    case 2:
      return vision::BoxF{width - x1, height - y1, width - x0, height - y0};
    case 3:
      // A 270 degree turn put (x, y) at (y, width - x).
      return vision::BoxF{width - std::max(y0, y1), std::min(x0, x1),
                          width - std::min(y0, y1), std::max(x0, x1)};
    default:
      return box;
  }
}

// Mapping, clipping and the degenerate check happen before suppression. A box
// that collapses inside the letterbox padding is not a detection: it must not
// take a slot, and it must not suppress a real box either.
std::vector<Candidate> mapToSource(std::vector<Candidate> candidates,
                                   const vision::ImageGeometry& geometry,
                                   std::int32_t tensorQuarters = 0) {
  std::vector<Candidate> mapped;
  mapped.reserve(candidates.size());
  const float outputWidth = static_cast<float>(geometry.outputWidth());
  const float outputHeight = static_cast<float>(geometry.outputHeight());
  for (Candidate& candidate : candidates) {
    if (tensorQuarters != 0) {
      candidate.box = unrotateBox(candidate.box, tensorQuarters, outputWidth, outputHeight);
    }
    const vision::BoxF source = clipToSource(geometry.mapBoxToSource(candidate.box), geometry);
    if (!(source.x1 > source.x0) || !(source.y1 > source.y0)) {
      continue;
    }
    candidate.box = source;
    mapped.push_back(candidate);
  }
  return mapped;
}

// `limit` counts detections that survive mapping, not input candidates.
std::vector<Detection> toDetections(const std::vector<Candidate>& candidates, std::size_t limit) {
  std::vector<Detection> detections;
  detections.reserve(std::min(candidates.size(), limit));
  for (const Candidate& candidate : candidates) {
    if (detections.size() >= limit) {
      break;
    }
    Detection detection;
    detection.classId = candidate.classId;
    detection.score = candidate.score;
    detection.box = candidate.box;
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
  const bool filtered = !options.classes.empty();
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
    // Rows are already final detections, so filtering here is the only place
    // that can happen before the cap — and the cap is what makes it matter.
    if (filtered &&
        !std::binary_search(options.classes.begin(), options.classes.end(),
                            static_cast<std::int32_t>(classIdFloat))) {
      continue;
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
  std::vector<Candidate> mapped = mapToSource(std::move(candidates), geometry, options.tensorQuarters);
  std::sort(mapped.begin(), mapped.end(), [](const Candidate& a, const Candidate& b) {
    return a.score > b.score;
  });
  // The cap applies to mapped, non-degenerate detections: capping the candidate
  // list first would let a high-scoring box in the padding band consume the only
  // slot and leave the caller with nothing.
  return toDetections(mapped, static_cast<std::size_t>(options.maxDetections));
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

  const bool filtered = !options.classes.empty();
  std::vector<Candidate> candidates;
  for (std::int64_t anchor = 0; anchor < anchors; ++anchor) {
    std::int64_t bestClass = -1;
    float bestScore = -std::numeric_limits<float>::infinity();
    // The model's own verdict decides the class: take the global maximum, then
    // check it against the whitelist. Choosing the best score *among* the
    // requested ids would re-label an anchor whose strongest class was not
    // asked for, reporting a weak second class as if the model had predicted it.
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
    // Still ahead of NMS and maxDetections: dropping an unwanted anchor here
    // keeps a rare requested class from being squeezed out by scored boxes of
    // a class nobody asked for.
    if (filtered && !std::binary_search(options.classes.begin(), options.classes.end(),
                                        static_cast<std::int32_t>(bestClass))) {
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

  std::vector<Candidate> mapped = mapToSource(std::move(candidates), geometry, options.tensorQuarters);
  const std::vector<Candidate> kept = suppress(std::move(mapped), options.iouThreshold);
  return toDetections(kept, static_cast<std::size_t>(options.maxDetections));
}

}  // namespace

std::vector<Detection> detectYolo(const core::TensorView& output,
                                  const vision::ImageGeometry& geometry,
                                  const DetectionOptions& options) {
  validateOptions(options);
  validateOutput(output);
  // The rotation is undone inside the output extent, which only works when that
  // extent is square: a quarter turn of a non-square tensor changes its shape,
  // and no preprocess plan produces one.
  if (options.tensorQuarters != 0 && options.tensorQuarters != 1 &&
      options.tensorQuarters != 2 && options.tensorQuarters != 3) {
    throw Error(Error::Code::InvalidArgument, "detectYolo: tensorQuarters must be 0..3");
  }
  if (options.tensorQuarters != 0 && geometry.outputWidth() != geometry.outputHeight()) {
    throw Error(Error::Code::InvalidArgument,
                "detectYolo: tensorQuarters needs a square output, got " +
                    std::to_string(geometry.outputWidth()) + "x" +
                    std::to_string(geometry.outputHeight()));
  }
  if (options.endToEnd) {
    return decodeEndToEnd(output, geometry, options);
  }
  return decodeRaw(output, geometry, options);
}

}  // namespace nitro_onnx::models
