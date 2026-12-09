#include "nitro_onnx/vision/native_access.hpp"

#include <exception>
#include <memory>
#include <string>
#include <utility>

#include "nitro_onnx/core/native_api_version.hpp"
#include "nitro_onnx/vision/error.hpp"

namespace nitro_onnx::vision {

namespace {

using CoreError = core::Error;
using CoreErrorCode = core::Error::Code;
using core::NativeError;
using core::NativeStatus;

// The two taxonomies overlap but are not identical. Everything vision reports
// as "cannot do that" has a core equivalent, so the code survives the boundary
// and only the message is vision's own wording.
CoreErrorCode toCoreCode(Error::Code code) {
  switch (code) {
    case Error::Code::InvalidArgument:
      return CoreErrorCode::InvalidArgument;
    case Error::Code::UnsupportedFormat:
    case Error::Code::UnsupportedOperation:
      // "This build cannot do that" and "this format is unsupported" fail the
      // same way for an orchestrator: the call cannot proceed as asked.
      return CoreErrorCode::UnsupportedType;
    case Error::Code::OutOfMemory:
      return CoreErrorCode::OutOfMemory;
    case Error::Code::Timeout:
      return CoreErrorCode::Timeout;
    case Error::Code::Cancelled:
      return CoreErrorCode::Cancelled;
    case Error::Code::DecodeFailed:
    case Error::Code::Internal:
      return CoreErrorCode::InternalError;
  }
  return CoreErrorCode::InternalError;
}

class BufferedImage final : public NativeImage {
 public:
  BufferedImage(std::shared_ptr<const ImageBuffer> buffer, PixelHosting hosting)
      : owner_(std::move(buffer)), view_(owner_->view()), hosting_(hosting) {}

  const ImageView& view() const override { return view_; }
  PixelHosting hosting() const override { return hosting_; }

 private:
  std::shared_ptr<const ImageBuffer> owner_;
  ImageView view_;
  PixelHosting hosting_;
};

// Pixels owned by somebody else: the view is copied, the owner is retained.
class RetainedImage final : public NativeImage {
 public:
  RetainedImage(const ImageView& view, std::shared_ptr<void> owner, PixelHosting hosting)
      : view_(view), owner_(std::move(owner)), hosting_(hosting) {}

  const ImageView& view() const override { return view_; }
  PixelHosting hosting() const override { return hosting_; }

 private:
  ImageView view_;
  std::shared_ptr<void> owner_;
  PixelHosting hosting_;
};

class PlanPipeline final : public NativePipeline {
 public:
  explicit PlanPipeline(PreprocessPlan plan) : plan_(std::move(plan)) {}

  bool usable() const override { return plan_.valid(); }
  const ImageOutputSpec& output() const override { return plan_.output(); }
  const ImageGeometry& geometry() const override { return plan_.geometry(); }

  NativeStatus process(const NativeImage& src, TensorBuffer& dst) const override {
    if (!plan_.valid()) {
      return NativeError{CoreErrorCode::InvalidArgument,
                         "pipeline is not compiled; compile the plan first"};
    }
    // The plan validates dst against its own output spec, so the mismatch check
    // stays in one place instead of being duplicated with different words.
    try {
      plan_.applyToTensor(src.view(), dst);
      return std::monostate{};
    } catch (const Error& error) {
      return NativeError{toCoreCode(error.code()), error.what()};
    } catch (const std::exception& error) {
      return NativeError{CoreErrorCode::InternalError, error.what()};
    }
  }

 private:
  PreprocessPlan plan_;
};

}  // namespace

std::shared_ptr<NativeImage> nativeImage(std::shared_ptr<const ImageBuffer> buffer,
                                         PixelHosting hosting) {
  if (!buffer) {
    return nullptr;
  }
  return std::make_shared<BufferedImage>(std::move(buffer), hosting);
}

std::shared_ptr<NativeImage> nativeImage(const ImageView& view, std::shared_ptr<void> owner,
                                         PixelHosting hosting) {
  if (!owner) {
    // An empty owner would be a plain view with no lifetime protection wearing
    // the name of an owning handle; the same rule ImageBuffer::adopt enforces.
    return nullptr;
  }
  return std::make_shared<RetainedImage>(view, std::move(owner), hosting);
}

std::shared_ptr<NativePipeline> nativePipeline(PreprocessPlan plan) {
  return std::make_shared<PlanPipeline>(std::move(plan));
}

const char* nativeApiVersion() noexcept { return core::nativeApiVersion(); }

}  // namespace nitro_onnx::vision
