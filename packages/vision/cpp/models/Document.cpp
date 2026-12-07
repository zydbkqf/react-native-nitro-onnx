#include "nitro_onnx/models/document.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::models {

namespace {

Quad mapQuad(const Quad& modelQuad, const vision::ImageGeometry& geometry) {
  return {geometry.mapPointToSource(modelQuad[0]), geometry.mapPointToSource(modelQuad[1]),
          geometry.mapPointToSource(modelQuad[2]), geometry.mapPointToSource(modelQuad[3])};
}

vision::BoxF boundsOf(const Quad& quad) {
  float x0 = quad[0].x;
  float y0 = quad[0].y;
  float x1 = quad[0].x;
  float y1 = quad[0].y;
  for (int i = 0; i < 4; ++i) {
    const vision::PointF& p = quad[static_cast<std::size_t>(i)];
    x0 = std::min(x0, p.x);
    y0 = std::min(y0, p.y);
    x1 = std::max(x1, p.x);
    y1 = std::max(y1, p.y);
  }
  return {x0, y0, x1, y1};
}

float quadArea(const Quad& quad) {
  return 0.5f * std::abs((quad[0].x * quad[1].y - quad[1].x * quad[0].y) +
                        (quad[1].x * quad[2].y - quad[2].x * quad[1].y) +
                        (quad[2].x * quad[3].y - quad[3].x * quad[2].y) +
                        (quad[3].x * quad[0].y - quad[0].x * quad[3].y));
}

void validateView(const core::TensorView& output, const char* name) {
  std::string why;
  if (!output.validate(why)) {
    throw Error(Error::Code::InvalidArgument, std::string(name) + ": " + why);
  }
  if (output.dtype != core::DType::Float32) {
    throw Error(Error::Code::UnsupportedOutput,
                std::string(name) + ": only Float32 outputs are decoded");
  }
}

Detection toDetection(const Quad& quad, float score) {
  Detection detection;
  detection.classId = 0;
  detection.score = score;
  detection.quad = quad;
  detection.box = boundsOf(quad);
  return detection;
}

float sigmoid(float value) { return 1.0f / (1.0f + std::exp(-value)); }

struct Component {
  std::int32_t count = 0;
  std::vector<vision::PointF> boundary;
};

std::vector<Component> components(const float* data, std::int32_t width, std::int32_t height,
                                  float threshold) {
  const std::size_t total = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  std::vector<std::uint8_t> visited(total, 0);
  std::vector<Component> result;
  // Indices, not int32: a probability map wider than INT32_MAX pixels would
  // truncate negative and index out of bounds below.
  std::vector<std::size_t> queue;
  queue.reserve(total / 8 + 1);

  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      const std::size_t index = static_cast<std::size_t>(y) * width + x;
      if (visited[index] != 0 || data[index] < threshold) {
        continue;
      }
      Component component;
      queue.clear();
      queue.push_back(index);
      visited[index] = 1;
      for (std::size_t head = 0; head < queue.size(); ++head) {
        const std::size_t current = queue[head];
        const std::int32_t cx = static_cast<std::int32_t>(current % static_cast<std::size_t>(width));
        const std::int32_t cy = static_cast<std::int32_t>(current / static_cast<std::size_t>(width));
        ++component.count;
        bool onBoundary = false;
        for (std::int32_t dy = -1; dy <= 1; ++dy) {
          for (std::int32_t dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) {
              continue;
            }
            const std::int32_t nx = cx + dx;
            const std::int32_t ny = cy + dy;
            if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
              onBoundary = true;
              continue;
            }
            const std::size_t neighbor = static_cast<std::size_t>(ny) * width + nx;
            if (data[neighbor] < threshold) {
              if (dx == 0 || dy == 0) {
                onBoundary = true;
              }
              continue;
            }
            if (visited[neighbor] == 0) {
              visited[neighbor] = 1;
              queue.push_back(neighbor);
            }
          }
        }
        if (onBoundary) {
          component.boundary.push_back(vision::PointF{
              .x = static_cast<float>(cx) + 0.5f,
              .y = static_cast<float>(cy) + 0.5f,
          });
        }
      }
      if (component.count > 0) {
        result.push_back(std::move(component));
      }
    }
  }
  return result;
}

// Extreme points on both diagonals. For a page photographed with perspective,
// the four corners are the extrema of x+y and x-y in the model's axis-aligned
// frame, which keeps the result a quadrilateral instead of a rotated rectangle.
Quad extremeQuad(const std::vector<vision::PointF>& points) {
  if (points.size() < 4) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectDocumentMask: the foreground has fewer than four boundary points");
  }
  const vision::PointF* topLeft = &points[0];
  const vision::PointF* bottomRight = &points[0];
  const vision::PointF* topRight = &points[0];
  const vision::PointF* bottomLeft = &points[0];
  for (const vision::PointF& p : points) {
    const float sum = p.x + p.y;
    const float diff = p.x - p.y;
    if (sum < topLeft->x + topLeft->y) {
      topLeft = &p;
    }
    if (sum > bottomRight->x + bottomRight->y) {
      bottomRight = &p;
    }
    if (diff > topRight->x - topRight->y) {
      topRight = &p;
    }
    if (diff < bottomLeft->x - bottomLeft->y) {
      bottomLeft = &p;
    }
  }
  return {*topLeft, *topRight, *bottomRight, *bottomLeft};
}

std::optional<Quad> extremeQuadOfMask(const std::vector<float>& data, std::int32_t width,
                                      std::int32_t height, float threshold,
                                      std::int32_t minSize) {
  std::int32_t count = 0;
  vision::PointF topLeft{0.0f, 0.0f};
  vision::PointF bottomRight{0.0f, 0.0f};
  vision::PointF topRight{0.0f, 0.0f};
  vision::PointF bottomLeft{0.0f, 0.0f};
  for (std::int32_t y = 0; y < height; ++y) {
    for (std::int32_t x = 0; x < width; ++x) {
      const std::size_t index = static_cast<std::size_t>(y) * width + x;
      if (data[index] < threshold) {
        continue;
      }
      const vision::PointF point{static_cast<float>(x) + 0.5f,
                                 static_cast<float>(y) + 0.5f};
      if (count == 0) {
        topLeft = bottomRight = topRight = bottomLeft = point;
      } else {
        if (point.x + point.y < topLeft.x + topLeft.y) topLeft = point;
        if (point.x + point.y > bottomRight.x + bottomRight.y) bottomRight = point;
        if (point.x - point.y > topRight.x - topRight.y) topRight = point;
        if (point.x - point.y < bottomLeft.x - bottomLeft.y) bottomLeft = point;
      }
      ++count;
    }
  }
  if (count < minSize) {
    return std::nullopt;
  }
  return Quad{topLeft, topRight, bottomRight, bottomLeft};
}

}  // namespace

std::optional<Detection> detectDocumentQuad(const core::TensorView& output,
                                            const vision::ImageGeometry& geometry,
                                            const DocumentQuadOptions& options) {
  validateView(output, "detectDocumentQuad");
  if (!std::isfinite(options.score) || options.score < 0.0f || options.score > 1.0f) {
    throw Error(Error::Code::InvalidArgument,
                "detectDocumentQuad: score must be finite and within 0..1");
  }
  const std::vector<std::int64_t>& shape = output.shape;
  std::int64_t values = 1;
  for (std::int64_t dim : shape) {
    values *= dim;
  }
  if (values != 8) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectDocumentQuad: expected eight coordinates, got shape with " +
                    std::to_string(values) + " values");
  }
  const float* data = static_cast<const float*>(output.data);
  for (int i = 0; i < 8; ++i) {
    if (!std::isfinite(data[i])) {
      throw Error(Error::Code::UnsupportedOutput,
                  "detectDocumentQuad: output carries a non-finite coordinate");
    }
  }

  const float modelWidth = static_cast<float>(geometry.outputWidth());
  const float modelHeight = static_cast<float>(geometry.outputHeight());
  Quad modelQuad;
  for (int i = 0; i < 4; ++i) {
    const float x = data[i * 2];
    const float y = data[i * 2 + 1];
    modelQuad[i] = options.normalized
                       ? vision::PointF{x * modelWidth, y * modelHeight}
                       : vision::PointF{x, y};
  }
  const Quad sourceQuad = mapQuad(modelQuad, geometry);
  if (quadArea(sourceQuad) <= 1e-3f) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectDocumentQuad: corners describe a degenerate quad");
  }
  return toDetection(sourceQuad, options.score);
}

std::optional<Detection> detectDocumentMask(const core::TensorView& output,
                                            const vision::ImageGeometry& geometry,
                                            const DocumentMaskOptions& options) {
  validateView(output, "detectDocumentMask");
  const std::vector<std::int64_t>& shape = output.shape;
  const bool four = shape.size() == 4 && shape[0] == 1 && shape[1] >= 1;
  const bool three = shape.size() == 3 && shape[0] == 1;
  const bool two = shape.size() == 2;
  if (!four && !three && !two) {
    // A DB head may expose [1, C, H, W]; channel 0 is the probability map.
    throw Error(Error::Code::UnsupportedOutput,
                "detectDocumentMask: expected [H, W], [1, H, W], [1, 1, H, W] or [1, C, H, W], got " +
                    std::to_string(shape.size()) + " dimensions");
  }
  const std::int32_t height = static_cast<std::int32_t>(shape[shape.size() - 2]);
  const std::int32_t width = static_cast<std::int32_t>(shape[shape.size() - 1]);
  if (height <= 0 || width <= 0) {
    throw Error(Error::Code::InvalidArgument, "detectDocumentMask: an output axis is empty");
  }
  if (!(options.threshold >= 0.0f && options.threshold <= 1.0f) || !std::isfinite(options.threshold)) {
    throw Error(Error::Code::InvalidArgument,
                "detectDocumentMask: threshold must be finite and within 0..1");
  }
  if (options.minSize <= 0) {
    throw Error(Error::Code::InvalidArgument, "detectDocumentMask: minSize must be positive");
  }

  const std::size_t total = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  const float* source = static_cast<const float*>(output.data);
  std::vector<float> selected(total);
  std::copy(source, source + total, selected.begin());

  if (options.activation == DocumentMaskActivation::Sigmoid) {
    std::transform(selected.begin(), selected.end(), selected.begin(), sigmoid);
  } else if (options.activation == DocumentMaskActivation::Auto) {
    // DB exports raw logits, which go negative or above one. A probability map
    // from a segmentation head never leaves 0..1, so no sigmoid is needed.
    const auto [low, high] = std::minmax_element(selected.begin(), selected.end());
    if (*low < 0.0f || *high > 1.2f) {
      std::transform(selected.begin(), selected.end(), selected.begin(), sigmoid);
    }
  }

  std::optional<Quad> modelQuad;
  if (options.region == DocumentMaskRegion::All) {
    modelQuad = extremeQuadOfMask(selected, width, height, options.threshold, options.minSize);
  } else {
    std::vector<Component> parts = components(selected.data(), width, height, options.threshold);
    const auto largest = std::max_element(parts.begin(), parts.end(),
                                          [](const Component& a, const Component& b) {
                                            return a.count < b.count;
                                          });
    if (largest != parts.end() && largest->count >= options.minSize) {
      modelQuad = extremeQuad(largest->boundary);
    }
  }
  if (!modelQuad.has_value()) {
    return std::nullopt;
  }
  const Quad sourceQuad = mapQuad(*modelQuad, geometry);
  if (quadArea(sourceQuad) <= 1e-3f) {
    return std::nullopt;
  }
  return toDetection(sourceQuad, 1.0f);
}

}  // namespace nitro_onnx::models
