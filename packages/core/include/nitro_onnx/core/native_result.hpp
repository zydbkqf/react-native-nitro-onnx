#pragma once

#include <string>
#include <variant>

#include "nitro_onnx/core/error.hpp"

namespace nitro_onnx::core {

// Failures cross package boundaries as values, not as thrown exceptions.
//
// Between two libraries built from this mono-repo (a static pod pair, or two
// .so files) a thrown `core::Error` usually caught fine, but "usually" is the
// whole problem: exception identity across dynamic libraries depends on type
// info merging, which varies with libc, visibility and linker flags. A variant
// has none of that: the caller switches on the alt and the message travels as
// a string it owns.
//
// `code` keeps the same enum as core::Error, so the error taxonomy does not
// fork; only the transport changes.
struct NativeError {
  Error::Code code = Error::Code::InternalError;
  std::string message;
};

// Success carries T; failure carries NativeError. T must not be a reference.
template <typename T>
using NativeResult = std::variant<T, NativeError>;

// For calls that produce nothing.
using NativeStatus = std::variant<std::monostate, NativeError>;

inline bool succeeded(const NativeError* error) noexcept { return error == nullptr; }

}  // namespace nitro_onnx::core
