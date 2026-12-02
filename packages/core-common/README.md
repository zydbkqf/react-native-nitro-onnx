# @react-native-nitro-onnx/core-common

The ONNX Runtime-free half of [`@react-native-nitro-onnx/core`](../core): dtype
definitions, `Error`, `TensorView` / `NativeResult`, `parallelFor`, and the native
API version string.

It exists so that a package which never runs a model can still speak core's
types. Vision links this pod / SwiftPM product alone, so an image-only build
never resolves the runtime pod, the runtime binary, CoreML or Accelerate.

## Scope

| Area | Here |
| --- | --- |
| `DType`, `elementSize`, `toString` | Yes |
| `Error` (`Code`, provider, ORT error number) | Yes — the type and its text, without ONNX Runtime |
| `TensorView`, `NativeResult`, `NativeStatus` | Yes — the package-to-package contract |
| `parallelFor` | Yes |
| `nativeApiVersion()` | Yes — a link-time symbol, not a macro |
| `Session`, `Tensor`, `Environment`, providers | No — they live in `core` and need ONNX Runtime |

Nothing in this package may include an `onnxruntime` header or the full core's
`session.hpp` / `tensor.hpp` / `environment.hpp`. `CMakeLists.txt` fails the
configure step if ONNX Runtime ever reaches its include interface.

## Build

Standard C++ only, no runtime needed:

```
cmake -S packages/core-common -B build-core-common -DNITRO_ONNX_CORE_COMMON_BUILD_TESTS=ON
cmake --build build-core-common
ctest --test-dir build-core-common
```

The contract tests (`cpp/tests/test_native_contract.cpp`) pin the ABI that
session, vision and integration consume: `TensorView::byteSize` / `validate`
arithmetic, `NativeResult` shape, and that `nativeApiVersion()` returns the npm
version of this package.
