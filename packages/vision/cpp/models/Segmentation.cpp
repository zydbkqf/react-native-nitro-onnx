#include "nitro_onnx/models/segmentation.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::models {

namespace {

constexpr std::int32_t kCoefficients = 32;

struct Candidate {
  std::int32_t classId = -1;
  float score = 0.0f;
  vision::BoxF box;
  std::int64_t anchor = 0;
};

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

void validate(const core::TensorView& predictions, const core::TensorView& prototypes) {
  std::string why;
  if (!predictions.validate(why)) {
    throw Error(Error::Code::InvalidArgument, "segmentYolo: predictions: " + why);
  }
  if (!prototypes.validate(why)) {
    throw Error(Error::Code::InvalidArgument, "segmentYolo: prototypes: " + why);
  }
  if (predictions.dtype != core::DType::Float32 || prototypes.dtype != core::DType::Float32) {
    throw Error(Error::Code::UnsupportedOutput,
                "segmentYolo: only Float32 outputs are decoded");
  }
  if (predictions.shape.size() != 3 || predictions.shape[0] != 1) {
    throw Error(Error::Code::UnsupportedOutput,
                "segmentYolo: predictions must be rank-3 with batch 1");
  }
  if (prototypes.shape.size() != 4 || prototypes.shape[0] != 1) {
    throw Error(Error::Code::UnsupportedOutput,
                "segmentYolo: prototypes must be [1, C, H, W] or [1, H, W, C]");
  }
}

std::int32_t protoChannelAxis(const core::TensorView& prototypes) {
  const std::vector<std::int64_t>& shape = prototypes.shape;
  if (shape[1] == kCoefficients) {
    return 1;
  }
  if (shape[3] == kCoefficients) {
    return 3;
  }
  throw Error(Error::Code::UnsupportedOutput,
              "segmentYolo: prototype tensor does not carry 32 channels");
}

}  // namespace

std::vector<Segmentation> segmentYolo(const core::TensorView& predictions,
                                      const core::TensorView& prototypes,
                                      const vision::ImageGeometry& geometry,
                                      const SegmentationOptions& options) {
  validate(predictions, prototypes);
  if (!std::isfinite(options.scoreThreshold) || options.scoreThreshold < 0.0f ||
      options.scoreThreshold > 1.0f) {
    throw Error(Error::Code::InvalidArgument,
                "segmentYolo: scoreThreshold must be finite and within 0..1");
  }
  if (!std::isfinite(options.iouThreshold) || options.iouThreshold < 0.0f ||
      options.iouThreshold > 1.0f) {
    throw Error(Error::Code::InvalidArgument,
                "segmentYolo: iouThreshold must be finite and within 0..1");
  }
  if (!std::isfinite(options.maskThreshold) || options.maskThreshold < 0.0f ||
      options.maskThreshold > 1.0f) {
    throw Error(Error::Code::InvalidArgument,
                "segmentYolo: maskThreshold must be finite and within 0..1");
  }
  if (options.maxDetections <= 0 || options.maxMaskExtent <= 0) {
    throw Error(Error::Code::InvalidArgument,
                "segmentYolo: maxDetections and maxMaskExtent must be positive");
  }

  const std::vector<std::int64_t>& pshape = predictions.shape;
  const std::int64_t first = pshape[1];
  const std::int64_t second = pshape[2];
  if (first == second) {
    throw Error(Error::Code::UnsupportedOutput,
                "segmentYolo: both prediction axes are equal, cannot tell channels apart");
  }
  const std::int64_t minimumChannels = 4 + kCoefficients + 1;
  // Predictions are [channels, anchors] or [anchors, channels]. A real export
  // has thousands of anchors, so when both axes are large the smaller one is
  // the channel axis: 116 vs 8400, not a guess based on which fits first.
  std::int64_t channels = 0;
  std::int64_t anchors = 0;
  bool channelFirst = false;
  if (second < minimumChannels) {
    channels = first;
    anchors = second;
    channelFirst = true;
  } else if (first < minimumChannels) {
    channels = second;
    anchors = first;
    channelFirst = false;
  } else {
    if (first == second) {
      throw Error(Error::Code::UnsupportedOutput,
                  "segmentYolo: square prediction head, cannot tell channels from anchors");
    }
    channels = std::min(first, second);
    anchors = std::max(first, second);
    channelFirst = first < second;
  }
  if (channels < minimumChannels) {
    throw Error(Error::Code::UnsupportedOutput,
                "segmentYolo: neither prediction axis can carry 32 coefficients plus a class");
  }
  if (channels < minimumChannels) {
    throw Error(Error::Code::UnsupportedOutput,
                "segmentYolo: predictions carry fewer than one class plus 32 mask coefficients");
  }
  const std::int64_t classes = channels - 4 - kCoefficients;
  const float* pred = static_cast<const float*>(predictions.data);
  const auto valueAt = [&](std::int64_t channel, std::int64_t anchor) {
    return channelFirst
               ? pred[static_cast<std::size_t>(channel) * static_cast<std::size_t>(anchors) +
                      static_cast<std::size_t>(anchor)]
               : pred[static_cast<std::size_t>(anchor) * static_cast<std::size_t>(channels) +
                      static_cast<std::size_t>(channel)];
  };
  const auto coefficientAt = [&](std::int32_t coefficient, std::int64_t anchor) {
    return valueAt(4 + classes + coefficient, anchor);
  };

  std::vector<Candidate> candidates;
  for (std::int64_t anchor = 0; anchor < anchors; ++anchor) {
    std::int64_t bestClass = -1;
    float bestScore = -std::numeric_limits<float>::infinity();
    for (std::int64_t c = 0; c < classes; ++c) {
      const float score = valueAt(4 + c, anchor);
      if (!std::isfinite(score)) {
        throw Error(Error::Code::UnsupportedOutput,
                    "segmentYolo: predictions carry a non-finite class score");
      }
      if (score > bestScore) {
        bestScore = score;
        bestClass = c;
      }
    }
    if (bestClass < 0 || bestScore < options.scoreThreshold) {
      continue;
    }
    const float cx = valueAt(0, anchor);
    const float cy = valueAt(1, anchor);
    const float width = valueAt(2, anchor);
    const float height = valueAt(3, anchor);
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(width) ||
        !std::isfinite(height)) {
      throw Error(Error::Code::UnsupportedOutput,
                  "segmentYolo: predictions carry a non-finite box");
    }
    vision::BoxF box = geometry.mapBoxToSource(
        {cx - width * 0.5f, cy - height * 0.5f, cx + width * 0.5f, cy + height * 0.5f});
    box.x0 = std::clamp(box.x0, 0.0f, static_cast<float>(geometry.sourceWidth()));
    box.y0 = std::clamp(box.y0, 0.0f, static_cast<float>(geometry.sourceHeight()));
    box.x1 = std::clamp(box.x1, 0.0f, static_cast<float>(geometry.sourceWidth()));
    box.y1 = std::clamp(box.y1, 0.0f, static_cast<float>(geometry.sourceHeight()));
    if (!(box.x1 > box.x0) || !(box.y1 > box.y0)) {
      continue;
    }
    candidates.push_back({static_cast<std::int32_t>(bestClass), bestScore, box, anchor});
  }

  std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
    return a.score > b.score;
  });
  std::vector<Candidate> kept;
  for (Candidate& candidate : candidates) {
    bool suppressed = false;
    for (const Candidate& other : kept) {
      if (other.classId == candidate.classId && iou(candidate.box, other.box) > options.iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push_back(std::move(candidate));
    }
    if (static_cast<std::int32_t>(kept.size()) >= options.maxDetections) {
      break;
    }
  }

  const std::vector<std::int64_t>& pshapeProto = prototypes.shape;
  const std::int32_t channelAxis = protoChannelAxis(prototypes);
  const std::int32_t protoHeight =
      static_cast<std::int32_t>(pshapeProto[channelAxis == 1 ? 2 : 1]);
  const std::int32_t protoWidth =
      static_cast<std::int32_t>(pshapeProto[channelAxis == 1 ? 3 : 2]);
  if (protoHeight <= 0 || protoWidth <= 0) {
    throw Error(Error::Code::InvalidArgument, "segmentYolo: prototype grid is empty");
  }
  const float* proto = static_cast<const float*>(prototypes.data);
  const auto protoAt = [&](std::int32_t coefficient, std::int32_t y, std::int32_t x) {
    const std::size_t index =
        channelAxis == 1 ? (static_cast<std::size_t>(coefficient) * protoHeight + y) * protoWidth + x
                         : (static_cast<std::size_t>(y) * protoWidth + x) * kCoefficients +
                               static_cast<std::size_t>(coefficient);
    return proto[index];
  };

  const float inputWidth = static_cast<float>(geometry.outputWidth());
  const float inputHeight = static_cast<float>(geometry.outputHeight());
  std::vector<Segmentation> result;
  result.reserve(kept.size());
  for (const Candidate& candidate : kept) {
    Segmentation segmentation;
    segmentation.classId = candidate.classId;
    segmentation.score = candidate.score;
    segmentation.box = candidate.box;

    const float boxWidth = candidate.box.x1 - candidate.box.x0;
    const float boxHeight = candidate.box.y1 - candidate.box.y0;
    segmentation.width =
        std::clamp(static_cast<std::int32_t>(std::ceil(boxWidth)), 1, options.maxMaskExtent);
    segmentation.height =
        std::clamp(static_cast<std::int32_t>(std::ceil(boxHeight)), 1, options.maxMaskExtent);
    segmentation.mask.resize(static_cast<std::size_t>(segmentation.width) *
                             static_cast<std::size_t>(segmentation.height), 0);

    // Coefficients define one probability per prototype cell; interpolating the
    // probability grid is both cheaper and smoother than interpolating 32 logits.
    std::vector<float> probability(static_cast<std::size_t>(protoWidth) *
                                   static_cast<std::size_t>(protoHeight), 0.0f);
    for (std::int32_t y = 0; y < protoHeight; ++y) {
      for (std::int32_t x = 0; x < protoWidth; ++x) {
        float logit = 0.0f;
        for (std::int32_t c = 0; c < kCoefficients; ++c) {
          logit += coefficientAt(c, candidate.anchor) * protoAt(c, y, x);
        }
        probability[static_cast<std::size_t>(y) * protoWidth + x] = 1.0f / (1.0f + std::exp(-logit));
      }
    }

    for (std::int32_t y = 0; y < segmentation.height; ++y) {
      const float sy = candidate.box.y0 +
                       (static_cast<float>(y) + 0.5f) * boxHeight /
                           static_cast<float>(segmentation.height);
      for (std::int32_t x = 0; x < segmentation.width; ++x) {
        const float sx = candidate.box.x0 +
                         (static_cast<float>(x) + 0.5f) * boxWidth /
                             static_cast<float>(segmentation.width);
        const vision::PointF modelPoint =
            geometry.mapPointToOutput(vision::PointF{sx, sy});
        if (modelPoint.x < 0.0f || modelPoint.y < 0.0f || modelPoint.x > inputWidth ||
            modelPoint.y > inputHeight) {
          continue;
        }
        const float protoX =
            std::clamp(modelPoint.x / inputWidth * protoWidth - 0.5f, 0.0f,
                       static_cast<float>(protoWidth - 1));
        const float protoY =
            std::clamp(modelPoint.y / inputHeight * protoHeight - 0.5f, 0.0f,
                       static_cast<float>(protoHeight - 1));
        const std::int32_t x0 = std::clamp(static_cast<std::int32_t>(std::floor(protoX)), 0,
                                           protoWidth - 1);
        const std::int32_t y0 = std::clamp(static_cast<std::int32_t>(std::floor(protoY)), 0,
                                           protoHeight - 1);
        const std::int32_t x1 = std::min(x0 + 1, protoWidth - 1);
        const std::int32_t y1 = std::min(y0 + 1, protoHeight - 1);
        const float fx = protoX - static_cast<float>(x0);
        const float fy = protoY - static_cast<float>(y0);
        const float top = probability[static_cast<std::size_t>(y0) * protoWidth + x0] * (1.0f - fx) +
                          probability[static_cast<std::size_t>(y0) * protoWidth + x1] * fx;
        const float bottom = probability[static_cast<std::size_t>(y1) * protoWidth + x0] * (1.0f - fx) +
                             probability[static_cast<std::size_t>(y1) * protoWidth + x1] * fx;
        const float value = top * (1.0f - fy) + bottom * fy;
        segmentation.mask[static_cast<std::size_t>(y) * segmentation.width + x] =
            value >= options.maskThreshold ? 255 : 0;
      }
    }
    result.push_back(std::move(segmentation));
  }
  return result;
}

}  // namespace nitro_onnx::models
