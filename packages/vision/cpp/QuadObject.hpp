#pragma once

#include <array>

#include "HybridQuadSpec.hpp"
#include "nitro_onnx/vision/image_geometry.hpp"

namespace margelo::nitro::onnx::vision {

class QuadObject final : public HybridQuadSpec {
 public:
  explicit QuadObject(std::array<nitro_onnx::vision::PointF, 4> points);

  Point getP0() override;
  Point getP1() override;
  Point getP2() override;
  Point getP3() override;
  double getX0() override;
  double getY0() override;
  double getX1() override;
  double getY1() override;
  double getX2() override;
  double getY2() override;
  double getX3() override;
  double getY3() override;

  Box toBox(std::optional<BoxOrigin> origin) override;

  const std::array<nitro_onnx::vision::PointF, 4>& points() const noexcept { return points_; }

 private:
  std::array<nitro_onnx::vision::PointF, 4> points_;
};

}  // namespace margelo::nitro::onnx::vision
