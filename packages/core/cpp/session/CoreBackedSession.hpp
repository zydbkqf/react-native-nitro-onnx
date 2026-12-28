#pragma once

#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "nitro_onnx/core/native_api_version.hpp"
#include "nitro_onnx/core/native_result.hpp"
#include "nitro_onnx/core/session.hpp"
#include "nitro_onnx/core/tensor.hpp"
#include "nitro_onnx/core/tensor_view.hpp"
#include "nitro_onnx/session/native_session.hpp"

namespace nitro_onnx::session {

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

  std::vector<std::string> activeProviders() const override {
    try {
      return session_->activeProviders();
    } catch (...) {
      return {};
    }
  }

  void finishProfiling() override {
    try {
      session_->finishProfiling();
    } catch (...) {
      // Diagnostic path: a profiling failure must not escape the session face.
    }
  }

  std::vector<core::ExecutionEvidence> executionEvidence() const override {
    try {
      return session_->executionEvidence();
    } catch (...) {
      return {};
    }
  }

  NativeResult<std::vector<Tensor>> run(const std::vector<std::string>& names,
                                        const std::vector<TensorView>& views,
                                        const std::vector<std::string>& outputNames) const override {
    // Everything is inside the boundary, including the argument checks and the
    // vector growth: this is the cross-library entry point, so an allocation
    // failure has to come back as a NativeError instead of escaping as an
    // exception the caller's ABI does not expect.
    try {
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

      return session_->run(names, tensors, outputNames);
    } catch (const core::Error& error) {
      return NativeError{error.code(), error.what()};
    } catch (const std::exception& error) {
      return NativeError{core::Error::Code::InternalError, error.what()};
    } catch (...) {
      // Non-std exceptions (a provider plugin's own throw, bad_alloc raised by
      // another CRT) must not unwind across the .so ABI either.
      return NativeError{core::Error::Code::InternalError, "unknown exception"};
    }
  }

 private:
  std::shared_ptr<core::Session> session_;
  std::vector<TensorInfo> inputs_;
  std::vector<TensorInfo> outputs_;
};


std::shared_ptr<NativeSession> coreBackedSession(std::shared_ptr<core::Session> session);

}  // namespace nitro_onnx::session
