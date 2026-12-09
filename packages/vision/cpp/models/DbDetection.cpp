#include "nitro_onnx/models/db_detection.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "nitro_onnx/models/error.hpp"

namespace nitro_onnx::models {

namespace {

struct Component {
  float scoreSum = 0.0f;
  std::int32_t count = 0;
  std::vector<vision::PointF> boundary;
};

void validateOutput(const core::TensorView& output) {
  std::string why;
  if (!output.validate(why)) {
    throw Error(Error::Code::InvalidArgument, "detectPaddleDb: " + why);
  }
  if (output.dtype != core::DType::Float32) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectPaddleDb: only Float32 probability maps are decoded");
  }
  const std::vector<std::int64_t>& shape = output.shape;
  const bool four = shape.size() == 4 && shape[0] == 1 && shape[1] == 1;
  const bool three = shape.size() == 3 && shape[0] == 1;
  if (!four && !three) {
    throw Error(Error::Code::UnsupportedOutput,
                "detectPaddleDb: expected [1, 1, H, W] or [1, H, W], got rank " +
                    std::to_string(shape.size()));
  }
  const std::int64_t height = shape[shape.size() - 2];
  const std::int64_t width = shape[shape.size() - 1];
  if (height <= 0 || width <= 0) {
    throw Error(Error::Code::InvalidArgument, "detectPaddleDb: an output axis is empty");
  }
}

void validateOptions(const DbDetectionOptions& options) {
  if (!(options.scoreThreshold >= 0.0f && options.scoreThreshold <= 1.0f)) {
    throw Error(Error::Code::InvalidArgument,
                "detectPaddleDb: scoreThreshold must be within 0..1");
  }
  if (!(options.unclipRatio >= 0.0f) || !std::isfinite(options.unclipRatio)) {
    throw Error(Error::Code::InvalidArgument,
                "detectPaddleDb: unclipRatio must be finite and non-negative");
  }
  if (options.minSize <= 0) {
    throw Error(Error::Code::InvalidArgument, "detectPaddleDb: minSize must be positive");
  }
  if (options.maxDetections <= 0) {
    throw Error(Error::Code::InvalidArgument,
                "detectPaddleDb: maxDetections must be positive");
  }
  if (options.tensorQuarters < 0 || options.tensorQuarters > 3) {
    throw Error(Error::Code::InvalidArgument,
                "detectPaddleDb: tensorQuarters must be 0, 1, 2 or 3");
  }
}

// 8-connected: a thin stroke can be diagonally connected, and treating it as
// two strokes would emit two boxes for one line.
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
        component.scoreSum += data[current];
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
              // A 4-neighbour outside the mask is a real edge; a diagonal
              // outside is still boundary-ish, but the four-way test is enough
              // for the hull below.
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
          component.boundary.push_back(
              vision::PointF{.x = static_cast<float>(cx) + 0.5f,
                             .y = static_cast<float>(cy) + 0.5f});
        }
      }

      if (component.count > 0) {
        result.push_back(std::move(component));
      }
    }
  }
  return result;
}

float cross(const vision::PointF& o, const vision::PointF& a, const vision::PointF& b) {
  return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

std::vector<vision::PointF> convexHull(std::vector<vision::PointF> points) {
  if (points.size() <= 2) {
    return points;
  }
  std::sort(points.begin(), points.end(), [](const vision::PointF& a, const vision::PointF& b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
  });
  points.erase(std::unique(points.begin(), points.end(),
                           [](const vision::PointF& a, const vision::PointF& b) {
                             return a.x == b.x && a.y == b.y;
                           }),
               points.end());
  if (points.size() <= 2) {
    return points;
  }

  std::vector<vision::PointF> hull(points.size() * 2);
  std::size_t k = 0;
  for (std::size_t i = 0; i < points.size(); ++i) {
    while (k >= 2 && cross(hull[k - 2], hull[k - 1], points[i]) <= 0.0f) {
      --k;
    }
    hull[k++] = points[i];
  }
  for (std::size_t i = points.size() - 1, t = k + 1; i > 0; --i) {
    while (k >= t && cross(hull[k - 2], hull[k - 1], points[i - 1]) <= 0.0f) {
      --k;
    }
    hull[k++] = points[i - 1];
  }
  hull.resize(k - 1);
  return hull;
}

struct Rect {
  vision::PointF center;
  float ux = 1.0f;
  float uy = 0.0f;
  float vx = 0.0f;
  float vy = 1.0f;
  float halfU = 0.0f;
  float halfV = 0.0f;
};

// Minimum-area rectangle over a convex hull. The hull is small for text lines
// (a few dozen points), so the O(h^2) projection over every hull edge is
// preferable to a rotating-calipers implementation whose tie handling is easy
// to get subtly wrong.
Rect minimumAreaRect(const std::vector<vision::PointF>& hull, const vision::BoxF& bounds) {
  Rect best;
  if (hull.size() < 3) {
    best.center = {.x = (bounds.x0 + bounds.x1) * 0.5f, .y = (bounds.y0 + bounds.y1) * 0.5f};
    best.halfU = (bounds.x1 - bounds.x0) * 0.5f;
    best.halfV = (bounds.y1 - bounds.y0) * 0.5f;
    return best;
  }

  float bestArea = std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < hull.size(); ++i) {
    const vision::PointF& a = hull[i];
    const vision::PointF& b = hull[(i + 1) % hull.size()];
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    const float length = std::sqrt(dx * dx + dy * dy);
    if (!(length > 1e-6f)) {
      continue;
    }
    const float ux = dx / length;
    const float uy = dy / length;
    const float vx = -uy;
    const float vy = ux;

    float minU = std::numeric_limits<float>::infinity();
    float maxU = -minU;
    float minV = minU;
    float maxV = -minU;
    for (const vision::PointF& p : hull) {
      const float pu = p.x * ux + p.y * uy;
      const float pv = p.x * vx + p.y * vy;
      minU = std::min(minU, pu);
      maxU = std::max(maxU, pu);
      minV = std::min(minV, pv);
      maxV = std::max(maxV, pv);
    }
    const float area = (maxU - minU) * (maxV - minV);
    if (area < bestArea) {
      bestArea = area;
      const float centerU = (minU + maxU) * 0.5f;
      const float centerV = (minV + maxV) * 0.5f;
      best.center = {.x = centerU * ux + centerV * vx, .y = centerU * uy + centerV * vy};
      best.ux = ux;
      best.uy = uy;
      best.vx = vx;
      best.vy = vy;
      best.halfU = (maxU - minU) * 0.5f;
      best.halfV = (maxV - minV) * 0.5f;
    }
  }
  return best;
}

vision::PointF corner(const Rect& rect, float signU, float signV) {
  return {.x = rect.center.x + rect.ux * rect.halfU * signU + rect.vx * rect.halfV * signV,
          .y = rect.center.y + rect.uy * rect.halfU * signU + rect.vy * rect.halfV * signV};
}

Quad orderedQuad(vision::PointF a, vision::PointF b, vision::PointF c, vision::PointF d) {
  std::vector<vision::PointF> p = {a, b, c, d};
  const float cx = (a.x + b.x + c.x + d.x) * 0.25f;
  const float cy = (a.y + b.y + c.y + d.y) * 0.25f;
  // Screen coordinates: increasing atan2 goes clockwise on screen. Starting at
  // the corner with the smallest x+y gives a stable top-left-ish first point.
  std::sort(p.begin(), p.end(), [cx, cy](const vision::PointF& l, const vision::PointF& r) {
    return std::atan2(l.y - cy, l.x - cx) < std::atan2(r.y - cy, r.x - cx);
  });
  std::size_t start = 0;
  for (std::size_t i = 1; i < p.size(); ++i) {
    if (p[i].x + p[i].y < p[start].x + p[start].y) {
      start = i;
    }
  }
  Quad quad;
  quad.p0 = p[start];
  quad.p1 = p[(start + 1) % 4];
  quad.p2 = p[(start + 2) % 4];
  quad.p3 = p[(start + 3) % 4];
  return quad;
}

vision::PointF clipPoint(vision::PointF p, const vision::ImageGeometry& geometry) {
  return {.x = std::clamp(p.x, 0.0f, static_cast<float>(geometry.sourceWidth())),
          .y = std::clamp(p.y, 0.0f, static_cast<float>(geometry.sourceHeight()))};
}

void mapQuad(Quad& quad, const vision::ImageGeometry& geometry) {
  quad.p0 = clipPoint(geometry.mapPointToSource(quad.p0), geometry);
  quad.p1 = clipPoint(geometry.mapPointToSource(quad.p1), geometry);
  quad.p2 = clipPoint(geometry.mapPointToSource(quad.p2), geometry);
  quad.p3 = clipPoint(geometry.mapPointToSource(quad.p3), geometry);
}

// Undoes a clockwise quarter turn of the output map: a point (x, y) in the
// turned map came from the original at one of the four positions below. `width`
// and `height` are the turned map's size, which is why a non-square map cannot
// be undone.
vision::PointF unrotatePoint(vision::PointF p, std::int32_t quarters, float width,
                             float height) {
  switch (quarters) {
    case 1:
      return {.x = p.y, .y = height - p.x};
    case 2:
      return {.x = width - p.x, .y = height - p.y};
    case 3:
      return {.x = width - p.y, .y = p.x};
    default:
      return p;
  }
}

vision::BoxF boundsOf(const Quad& quad) {
  return {.x0 = std::min({quad.p0.x, quad.p1.x, quad.p2.x, quad.p3.x}),
          .y0 = std::min({quad.p0.y, quad.p1.y, quad.p2.y, quad.p3.y}),
          .x1 = std::max({quad.p0.x, quad.p1.x, quad.p2.x, quad.p3.x}),
          .y1 = std::max({quad.p0.y, quad.p1.y, quad.p2.y, quad.p3.y})};
}

}  // namespace

std::vector<Detection> detectPaddleDb(const core::TensorView& output,
                                     const vision::ImageGeometry& geometry,
                                     const DbDetectionOptions& options) {
  validateOutput(output);
  validateOptions(options);

  const std::vector<std::int64_t>& shape = output.shape;
  const std::int32_t height = static_cast<std::int32_t>(shape[shape.size() - 2]);
  const std::int32_t width = static_cast<std::int32_t>(shape[shape.size() - 1]);
  if (options.tensorQuarters != 0 && height != width) {
    // The turn happened around the square tensor the session was fed, so only a
    // square probability map carries enough information to undo it.
    throw Error(Error::Code::InvalidArgument,
                "detectPaddleDb: tensorQuarters needs a square probability map");
  }
  const float* data = static_cast<const float*>(output.data);
  const std::size_t total = static_cast<std::size_t>(width) * height;
  for (std::size_t i = 0; i < total; ++i) {
    if (!std::isfinite(data[i])) {
      throw Error(Error::Code::UnsupportedOutput,
                  "detectPaddleDb: the probability map carries a non-finite value");
    }
  }

  std::vector<Detection> detections;
  for (const Component& component : components(data, width, height, options.scoreThreshold)) {
    if (component.count < options.minSize * options.minSize) {
      continue;
    }

    vision::BoxF bounds{.x0 = std::numeric_limits<float>::infinity(),
                        .y0 = std::numeric_limits<float>::infinity(),
                        .x1 = -std::numeric_limits<float>::infinity(),
                        .y1 = -std::numeric_limits<float>::infinity()};
    for (const vision::PointF& p : component.boundary) {
      bounds.x0 = std::min(bounds.x0, p.x);
      bounds.y0 = std::min(bounds.y0, p.y);
      bounds.x1 = std::max(bounds.x1, p.x);
      bounds.y1 = std::max(bounds.y1, p.y);
    }
    if (!(bounds.x1 > bounds.x0) || !(bounds.y1 > bounds.y0)) {
      continue;
    }

    const Rect rect = minimumAreaRect(convexHull(component.boundary), bounds);
    if (rect.halfU * 2.0f < options.minSize || rect.halfV * 2.0f < options.minSize) {
      continue;
    }

    // PaddleOCR offsets a polygon by `area * ratio / perimeter`; for a
    // rectangle that is the same distance on all four sides.
    const float area = 4.0f * rect.halfU * rect.halfV;
    const float perimeter = 4.0f * (rect.halfU + rect.halfV);
    const float distance = perimeter > 0.0f ? area * options.unclipRatio / perimeter : 0.0f;
    const float halfU = rect.halfU + distance;
    const float halfV = rect.halfV + distance;

    Quad quad = orderedQuad(corner({rect.center, rect.ux, rect.uy, rect.vx, rect.vy, halfU, halfV},
                                   -1.0f, -1.0f),
                            corner({rect.center, rect.ux, rect.uy, rect.vx, rect.vy, halfU, halfV},
                                   1.0f, -1.0f),
                            corner({rect.center, rect.ux, rect.uy, rect.vx, rect.vy, halfU, halfV},
                                   1.0f, 1.0f),
                            corner({rect.center, rect.ux, rect.uy, rect.vx, rect.vy, halfU, halfV},
                                   -1.0f, 1.0f));
    if (options.tensorQuarters != 0) {
      const float mapWidth = static_cast<float>(width);
      const float mapHeight = static_cast<float>(height);
      for (vision::PointF* point : {&quad.p0, &quad.p1, &quad.p2, &quad.p3}) {
        *point = unrotatePoint(*point, options.tensorQuarters, mapWidth, mapHeight);
      }
      quad = orderedQuad(quad.p0, quad.p1, quad.p2, quad.p3);
    }
    mapQuad(quad, geometry);

    Detection detection;
    detection.classId = 0;
    detection.score = component.scoreSum / static_cast<float>(component.count);
    detection.box = boundsOf(quad);
    if (!(detection.box.x1 > detection.box.x0) || !(detection.box.y1 > detection.box.y0)) {
      continue;
    }
    detection.quad = quad;
    detections.push_back(detection);
  }

  std::sort(detections.begin(), detections.end(),
            [](const Detection& a, const Detection& b) { return a.score > b.score; });
  if (detections.size() > static_cast<std::size_t>(options.maxDetections)) {
    detections.resize(static_cast<std::size_t>(options.maxDetections));
  }
  return detections;
}

}  // namespace nitro_onnx::models
