#pragma once

// Internal bridge between the native error taxonomy and the JS wire contract.
// The Nitro Promise rejection reaches JavaScript as a plain JSError carrying
// only `what()`, so the code travels as a stable prefix `nv::<code>: <message>`.
// `src/errors.ts` parses that prefix back into a `VisionError`.

#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <system_error>

#include <NitroModules/Promise.hpp>
#include <NitroModules/ThreadPool.hpp>

#include "nitro_onnx/core/error.hpp"
#include "nitro_onnx/vision/error.hpp"

namespace margelo::nitro::onnx::vision::wire {

// Vision code → stable snake_case token carried on the JS wire.
inline const char* wireCode(nitro_onnx::vision::Error::Code code) noexcept {
  switch (code) {
    case nitro_onnx::vision::Error::Code::InvalidArgument:
      return "invalid_argument";
    case nitro_onnx::vision::Error::Code::UnsupportedFormat:
      return "unsupported_format";
    case nitro_onnx::vision::Error::Code::UnsupportedOperation:
      return "unsupported_operation";
    case nitro_onnx::vision::Error::Code::DecodeFailed:
      return "decode_failed";
    case nitro_onnx::vision::Error::Code::OutOfMemory:
      return "out_of_memory";
    case nitro_onnx::vision::Error::Code::Internal:
      return "internal";
    case nitro_onnx::vision::Error::Code::Timeout:
      return "timeout";
    case nitro_onnx::vision::Error::Code::Cancelled:
      return "cancelled";
  }
  return "internal";
}

// Builds a plain runtime_error whose `what()` is the wire form the JS parser
// expects. Internal callers keep using `Error`; only the boundary wraps it.
inline std::runtime_error wireError(nitro_onnx::vision::Error::Code code,
                                    const std::string& message) {
  return std::runtime_error(std::string("nv::") + wireCode(code) + ": " + message);
}

namespace {

nitro_onnx::vision::Error::Code coreToVisionCode(nitro_onnx::core::Error::Code code) {
  using CoreCode = nitro_onnx::core::Error::Code;
  switch (code) {
    case CoreCode::InvalidArgument:
      return nitro_onnx::vision::Error::Code::InvalidArgument;
    case CoreCode::UnsupportedType:
    case CoreCode::ProviderUnavailable:
    case CoreCode::ProviderInitializationFailed:
      return nitro_onnx::vision::Error::Code::UnsupportedOperation;
    case CoreCode::OutOfMemory:
      return nitro_onnx::vision::Error::Code::OutOfMemory;
    case CoreCode::Timeout:
      return nitro_onnx::vision::Error::Code::Timeout;
    case CoreCode::Cancelled:
      return nitro_onnx::vision::Error::Code::Cancelled;
    case CoreCode::ModelLoadFailed:
    case CoreCode::SessionCreationFailed:
    case CoreCode::InferenceFailed:
    case CoreCode::InternalError:
      return nitro_onnx::vision::Error::Code::Internal;
  }
  return nitro_onnx::vision::Error::Code::Internal;
}

}  // namespace

// Classifies any exception and returns a wire-form exception_ptr. Unknown
// exceptions map to `internal` rather than losing the failure entirely.
inline std::exception_ptr normalize(std::exception_ptr error) {
  if (error == nullptr) {
    return error;
  }
  try {
    std::rethrow_exception(error);
  } catch (const nitro_onnx::vision::Error& e) {
    return std::make_exception_ptr(wireError(e.code(), e.what()));
  } catch (const nitro_onnx::core::Error& e) {
    return std::make_exception_ptr(wireError(coreToVisionCode(e.code()), e.what()));
  } catch (const std::invalid_argument& e) {
    return std::make_exception_ptr(
        wireError(nitro_onnx::vision::Error::Code::InvalidArgument, e.what()));
  } catch (const std::out_of_range& e) {
    return std::make_exception_ptr(
        wireError(nitro_onnx::vision::Error::Code::InvalidArgument, e.what()));
  } catch (const std::bad_alloc& e) {
    return std::make_exception_ptr(
        wireError(nitro_onnx::vision::Error::Code::OutOfMemory, e.what()));
  } catch (const std::exception& e) {
    return std::make_exception_ptr(
        wireError(nitro_onnx::vision::Error::Code::Internal, e.what()));
  } catch (...) {
    return std::make_exception_ptr(
        wireError(nitro_onnx::vision::Error::Code::Internal, "unknown native error"));
  }
}

// Promise runners mirroring `Promise<T>::async`, but rejecting a normalized wire
// error so the code survives the boundary.
template <typename T>
inline std::shared_ptr<margelo::nitro::Promise<T>> asyncWire(std::function<T()> run) {
  auto promise = margelo::nitro::Promise<T>::create();
  margelo::nitro::ThreadPool::shared().run([run = std::move(run), promise]() {
    try {
      promise->resolve(run());
    } catch (...) {
      promise->reject(normalize(std::current_exception()));
    }
  });
  return promise;
}

inline std::shared_ptr<margelo::nitro::Promise<void>> asyncWireVoid(
    std::function<void()> run) {
  auto promise = margelo::nitro::Promise<void>::create();
  margelo::nitro::ThreadPool::shared().run([run = std::move(run), promise]() {
    try {
      run();
      promise->resolve();
    } catch (...) {
      promise->reject(normalize(std::current_exception()));
    }
  });
  return promise;
}

// Immediately rejected promise carrying a normalized wire error.
template <typename T>
inline std::shared_ptr<margelo::nitro::Promise<T>> rejectedNormalized(
    std::exception_ptr error) {
  return margelo::nitro::Promise<T>::rejected(normalize(error));
}

}  // namespace margelo::nitro::onnx::vision::wire
