#include "PipelineObject.hpp"

#include <NitroModules/ArrayBuffer.hpp>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "ImageObject.hpp"
#include "VisionConversions.hpp"

namespace margelo::nitro::onnx::vision {

PipelineObject::PipelineObject() : HybridObject(TAG) {}

void PipelineObject::compile(const nv::ImageView& source) {
  plan_ = nv::PreprocessPlan::compile(source, options_);
  native_ = nv::nativePipeline(plan_);
  sourceKnown_ = true;
  sourceWidth_ = source.width;
  sourceHeight_ = source.height;
  sourceFormat_ = source.format;
}

std::shared_ptr<Promise<void>> PipelineObject::initialize(const PipelineConfig& config) {
  // Everything that can be wrong with the configuration is checked here, on the
  // JS thread, so the caller gets a rejected-by-time-it-is-returned answer rather
  // than a surprise on the first frame.
  nv::PreprocessOptions options = toNativeOptions(config);

  std::lock_guard<std::mutex> guard(mutex_);
  options_ = std::move(options);
  declaredInput_ = config.input;
  plan_ = nv::PreprocessPlan();
  native_.reset();
  sourceKnown_ = false;
  initialized_ = true;

  if (declaredInput_.has_value()) {
    // compile() plans only, so a synthetic view over the declared extent is
    // enough: no pixels are allocated before the first frame arrives.
    const nv::ImageView specView = makeSpecView(*declaredInput_);
    compile(specView);
  }
  auto promise = Promise<void>::create();
  promise->resolve();
  return promise;
}

bool PipelineObject::isInitialized() {
  std::lock_guard<std::mutex> guard(mutex_);
  return initialized_;
}

TensorSpec PipelineObject::getOutput() {
  std::lock_guard<std::mutex> guard(mutex_);
  if (!plan_.valid()) {
    throw std::invalid_argument(
        "pipeline: no output yet; call initialize() with input, or process one frame");
  }
  const nv::ImageOutputSpec& spec = plan_.output();
  TensorSpec result;
  result.shape = toJsShape(spec.shape);
  result.dtype = TensorDType::FLOAT32;
  result.layout = toJsLayout(options_.layout);
  result.byteSize = static_cast<double>(spec.byteSize);
  return result;
}

nv::ImageView PipelineObject::checkedView(const std::shared_ptr<ImageObject>& image) {
  if (!image) {
    throw std::invalid_argument("pipeline: expected an Image object");
  }
  const nv::ImageView view = image->view();
  if (declaredInput_.has_value()) {
    const ImageSpec& declared = *declaredInput_;
    const bool mismatch = view.width != toExtent(declared.width, "input.width") ||
                          view.height != toExtent(declared.height, "input.height") ||
                          view.format != toNativePixelFormat(declared.format);
    if (mismatch) {
      // A different frame than declared means the plan compiled for the wrong
      // geometry; silently recompiling would hide a caller bug behind numbers.
      throw std::invalid_argument(
          "pipeline: frame does not match the declared input (" +
          std::to_string(view.width) + "x" + std::to_string(view.height) +
          " vs declared " + std::to_string(static_cast<std::int64_t>(declared.width)) + "x" +
          std::to_string(static_cast<std::int64_t>(declared.height)) + ")");
    }
    return view;
  }
  if (!plan_.valid() || !sourceKnown_ || sourceWidth_ != view.width ||
      sourceHeight_ != view.height || sourceFormat_ != view.format) {
    compile(view);
  }
  return view;
}

std::shared_ptr<Promise<ImageTensor>> PipelineObject::process(
    const std::shared_ptr<HybridImageSpec>& image) {
  std::shared_ptr<ImageObject> object = std::dynamic_pointer_cast<ImageObject>(image);
  nv::ImageView view;
  nv::PreprocessPlan plan;
  std::vector<std::int64_t> shape;
  std::size_t bytes = 0;
  ImageGeometry geometry;
  {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!initialized_) {
      throw std::invalid_argument("pipeline: initialize() first");
    }
    view = checkedView(object);
    plan = plan_;
    const nv::ImageOutputSpec& spec = plan_.output();
    shape = spec.shape;
    bytes = spec.byteSize;
    geometry = toJsGeometry(plan_.geometry());
  }

  // The worker owns its own scratch buffer: sharing the member would make two
  // concurrent frames write into the same tensor.
  return Promise<ImageTensor>::async([object, view, plan, shape, bytes, geometry]() {
    nv::TensorBuffer scratch = nv::TensorBuffer::alloc(shape);
    plan.applyToTensor(view, scratch);
    // Positional: the generated struct has an explicit constructor, so a
    // designated-initializer list is not an aggregate init for it.
    return ImageTensor(toJsShape(shape), TensorDType::FLOAT32,
                       ArrayBuffer::copy(static_cast<const std::uint8_t*>(scratch.data()), bytes),
                       geometry);
  });
}

std::shared_ptr<Promise<void>> PipelineObject::processInto(
    const std::shared_ptr<HybridImageSpec>& image, const std::shared_ptr<ArrayBuffer>& dst) {
  std::shared_ptr<ImageObject> object = std::dynamic_pointer_cast<ImageObject>(image);
  if (dst == nullptr) {
    throw std::invalid_argument("pipeline: processInto needs a destination buffer");
  }
  nv::ImageView view;
  nv::PreprocessPlan plan;
  std::vector<std::int64_t> shape;
  std::size_t expected = 0;
  {
    std::lock_guard<std::mutex> guard(mutex_);
    if (!initialized_) {
      throw std::invalid_argument("pipeline: initialize() first");
    }
    view = checkedView(object);
    plan = plan_;
    shape = plan_.output().shape;
    expected = plan_.output().byteSize;
  }
  if (dst->size() < expected) {
    throw std::invalid_argument("pipeline: destination is " + std::to_string(dst->size()) +
                                " bytes, output needs " + std::to_string(expected));
  }

  // A JS-owned buffer is only writable from the JS thread, which is also why a
  // plain `ArrayBuffer` cannot be filled by a worker. In that case the frame is
  // preprocessed right here and the returned promise is already resolved; the
  // alternative would be silently writing into JS memory from another thread.
  if (!dst->isOwner()) {
    nv::TensorBuffer target = nv::TensorBuffer::borrow(dst->data(), expected, shape);
    plan.applyToTensor(view, target);
    auto done = Promise<void>::create();
    done->resolve();
    return done;
  }

  // Native buffer: a frame produced by an earlier `process()` call. The pointer
  // is taken here and the buffer is kept alive by the lambda, so the worker
  // writes straight into it with no intermediate copy.
  std::uint8_t* memory = dst->data();
  // `object` is captured only to keep the pixels alive: `view` points into the
  // ImageBuffer it owns, and JS may drop the handle before the worker runs.
  return Promise<void>::async([object, view, plan, shape, dst, memory, expected]() {
    (void)object;
    nv::TensorBuffer target = nv::TensorBuffer::borrow(memory, expected, shape);
    plan.applyToTensor(view, target);
  });
}

std::shared_ptr<nv::NativePipeline> PipelineObject::nativePipeline() const {
  std::lock_guard<std::mutex> guard(mutex_);
  return native_;
}

}  // namespace margelo::nitro::onnx::vision
