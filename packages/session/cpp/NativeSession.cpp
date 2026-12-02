#include "nitro_onnx/session/native_session.hpp"

#include <HybridSessionSpec.hpp>

#include <cstddef>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "SessionObject.hpp"
#include "nitro_onnx/core/native_api_version.hpp"

namespace nitro_onnx::session {

namespace {

using core::NativeError;
using core::NativeResult;
using core::Tensor;
using core::TensorInfo;
using core::TensorView;

// Keeps the concrete session behind shared_ptr<core::Session>; the handle does
// not know about SessionObject, so the Nitro object can be collected while a
// task still runs.
class CoreBackedSession final : public NativeSession {
 public:
  explicit CoreBackedSession(std::shared_ptr<core::Session> session)
      : session_(std::move(session)),
        inputs_(session_->metadata().inputs),
        outputs_(session_->metadata().outputs) {}

  const char* apiVersion() const noexcept override { return core::nativeApiVersion(); }

  const std::vector<TensorInfo>& inputs() const override { return inputs_; }
  const std::vector<TensorInfo>& outputs() const override { return outputs_; }

  NativeResult<std::vector<Tensor>> run(const std::vector<std::string>& names,
                                        const std::vector<TensorView>& views,
                                        const std::vector<std::string>& outputNames) const override {
    if (names.size() != views.size()) {
      return NativeError{core::Error::Code::InvalidArgument,
                         "got " + std::to_string(names.size()) + " names for " +
                             std::to_string(views.size()) + " tensors"};
    }

    std::vector<Tensor> tensors;
    tensors.reserve(views.size());
    for (std::size_t i = 0; i < views.size(); ++i) {
      const TensorView& view = views[i];
      std::string why;
      if (!view.validate(why)) {
        return NativeError{core::Error::Code::InvalidArgument,
                           "input \"" + names[i] + "\": " + why};
      }
      // Borrows the caller's bytes. No copy happens here on purpose: the whole
      // point of the native path is that a preprocessed frame reaches ONNX
      // Runtime without a staging buffer in between.
      tensors.push_back(Tensor::fromData(view.data, view.bytes, view.shape, view.dtype));
    }

    try {
      return session_->run(names, tensors, outputNames);
    } catch (const core::Error& error) {
      return NativeError{error.code(), error.what()};
    } catch (const std::exception& error) {
      return NativeError{core::Error::Code::InternalError, error.what()};
    }
  }

 private:
  std::shared_ptr<core::Session> session_;
  std::vector<TensorInfo> inputs_;
  std::vector<TensorInfo> outputs_;
};

}  // namespace

std::shared_ptr<NativeSession> nativeSession(
    const std::shared_ptr<margelo::nitro::onnx::session::HybridSessionSpec>& session) {
  if (!session) {
    return nullptr;
  }
  // The cast runs inside the package that created the object, so the concrete
  // type's type information is not duplicated across libraries.
  auto object = std::dynamic_pointer_cast<margelo::nitro::onnx::session::SessionObject>(session);
  if (!object || !object->coreSession()) {
    return nullptr;
  }
  return std::make_shared<CoreBackedSession>(object->coreSession());
}

}  // namespace nitro_onnx::session
