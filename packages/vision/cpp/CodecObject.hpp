#pragma once

#include "HybridImageCodecSpec.hpp"

namespace margelo::nitro::onnx::vision {

// `ImageCodec`: stateless JPEG / PNG / WebP decoder.
//
// Stateless is load-bearing: the object holds nothing but code, so one codec can
// be used from any caller and concurrent decodes cannot interfere.
class CodecObject final : public HybridImageCodecSpec {
 public:
  CodecObject() : HybridObject(TAG) {}

  ImageContainer identify(const std::shared_ptr<ArrayBuffer>& bytes) override;
  std::shared_ptr<Promise<std::shared_ptr<HybridImageSpec>>> decode(
      const std::shared_ptr<ArrayBuffer>& bytes, const std::optional<DecodeOptions>& options) override;
};

}  // namespace margelo::nitro::onnx::vision
