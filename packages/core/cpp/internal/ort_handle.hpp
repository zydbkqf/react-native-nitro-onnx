#pragma once

#include <memory>

#include "internal/api.hpp"

namespace nitro_onnx::core::detail {

struct SessionDeleter {
  void operator()(OrtSession* handle) const noexcept {
    if (handle != nullptr) {
      api().ReleaseSession(handle);
    }
  }
};

struct SessionOptionsDeleter {
  void operator()(OrtSessionOptions* handle) const noexcept {
    if (handle != nullptr) {
      api().ReleaseSessionOptions(handle);
    }
  }
};

struct ValueDeleter {
  void operator()(OrtValue* handle) const noexcept {
    if (handle != nullptr) {
      api().ReleaseValue(handle);
    }
  }
};

struct TypeInfoDeleter {
  void operator()(OrtTypeInfo* handle) const noexcept {
    if (handle != nullptr) {
      api().ReleaseTypeInfo(handle);
    }
  }
};

struct RunOptionsDeleter {
  void operator()(OrtRunOptions* handle) const noexcept {
    if (handle != nullptr) {
      api().ReleaseRunOptions(handle);
    }
  }
};

using SessionPtr = std::unique_ptr<OrtSession, SessionDeleter>;
using SessionOptionsPtr = std::unique_ptr<OrtSessionOptions, SessionOptionsDeleter>;
using ValuePtr = std::unique_ptr<OrtValue, ValueDeleter>;
using TypeInfoPtr = std::unique_ptr<OrtTypeInfo, TypeInfoDeleter>;

}  // namespace nitro_onnx::core::detail
