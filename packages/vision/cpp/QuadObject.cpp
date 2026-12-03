#include "QuadObject.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace margelo::nitro::onnx::vision {

QuadObject::QuadObject(std::array<nitro_onnx::vision::PointF, 4> points)
    : HybridObject(TAG), points_(points) {}

Point QuadObject::getP0() {
  return Point(points_[0].x, points_[0].y);
}

Point QuadObject::getP1() {
  return Point(points_[1].x, points_[1].y);
}

Point QuadObject::getP2() {
  return Point(points_[2].x, points_[2].y);
}

Point QuadObject::getP3() {
  return Point(points_[3].x, points_[3].y);
}

double QuadObject::getX0() { return points_[0].x; }
double QuadObject::getY0() { return points_[0].y; }
double QuadObject::getX1() { return points_[1].x; }
double QuadObject::getY1() { return points_[1].y; }
double QuadObject::getX2() { return points_[2].x; }
double QuadObject::getY2() { return points_[2].y; }
double QuadObject::getX3() { return points_[3].x; }
double QuadObject::getY3() { return points_[3].y; }

Box QuadObject::toBox(std::optional<BoxOrigin> origin) {
  float left = points_[0].x;
  float top = points_[0].y;
  float right = left;
  float bottom = top;
  for (const auto& point : points_) {
    left = std::min(left, point.x);
    top = std::min(top, point.y);
    right = std::max(right, point.x);
    bottom = std::max(bottom, point.y);
  }
  const double width = static_cast<double>(right) - left;
  const double height = static_cast<double>(bottom) - top;
  const bool centred = origin.value_or(BoxOrigin::TOP_LEFT) == BoxOrigin::CENTER;
  return Box(centred ? 0.5 * (left + right) : left, centred ? 0.5 * (top + bottom) : top,
             width, height);
}

}  // namespace margelo::nitro::onnx::vision
