# Architecture

## Package split

The monorepo separates the ONNX runtime from each task domain so a consumer
installs one vision package and does not need to understand the internal targets.

| Package | Role | JS entry |
| --- | --- | --- |
| `core` | C++ between Nitro packages and ORT C API: environment, session lifecycle, tensor creation, model metadata, provider selection | none (C++ only) |
| `runtime-android` | ORT 1.28.2 prebuilt `.so` for Android (arm64-v8a, armeabi-v7a, x86, x86_64) | none |
| `runtime-ios` | ORT prebuilt framework for iOS | none |
| `runtime-android-qnn` | optional Qualcomm HTP build; arm64-v8a with CPU fallback | none, opt-in |
| `vision` | task objects, image decode/geometry/preprocess/postprocess, public API | `@react-native-nitro-onnx/vision` |

`vision` depends on `core`, `runtime-android`, `runtime-ios`. The optional QNN
runtime is documented for manual installation and is not pulled in automatically.

## Native layering inside `vision`

```
JS spec (src/specs/*.nitro.ts)
        │  Nitro codegen
        ▼
Hybrid task objects (cpp/*Object.{hpp,cpp})
        │
        ▼
vision integration / pipeline layer (cpp/integration, pipeline, image)
        │
        ▼
core session (nitro_onnx_core)  →  ONNX Runtime C API
```

- Each hybrid object owns its `State`: mutex, loaded flag, generation counter and
  the ORT session(s). OCR additionally owns a recognizer slot and a classifier
  slot with their own state and generation.
- The image layer decodes pixels into a native-owned `Image` (format, width,
  height, planes). Pixel data does not cross to JS until `toArrayBuffer()` is
  called for an explicit copy.
- Preprocess (crop, resize, pad, normalize, dtype) and postprocess (decode boxes,
  masks, keypoints, text) stay native; JS receives plain result structs.
- `error_wire.hpp` normalizes every native exception into the wire message
  `nv::<snake_code>: <message>`; the JS entry resolves it back to a `VisionError`.

## Session and threading

- The process-wide ORT environment is created lazily and owned by `core`.
- A task object runs at most one inference in flight; concurrent callers queue on
  that session. Batch is the supported path for several inputs at once.
- Load and inference run off the JS thread through the Nitro async boundary;
  state and geometry reads are synchronous snapshots under the mutex.
- Generation counters make it impossible for an in-flight callback to mutate a
  session that was unloaded or reloaded while it was running.

## Data ownership

- Decoded `Image` owns its pixel planes; JS gets a reference plus an explicit copy
  on demand.
- Result `ArrayBuffer`s (`Embedding.data`, mask buffers) are copied out to JS and
  are owned by the returned struct.
- Internal pipeline types (`ImagePipeline`, `ImageTensor`, `TensorSpec`, …) stay
  native and are not part of the public export; see `API_COMPATIBILITY.md`.

## Provider model

- Default EP selection is CPU. CoreML / XNNPACK / QNN / NNAPI are optional or
  experimental on their platforms; their availability and fallback behavior are
  described in the platform and troubleshooting guides, not in this contract.
- `session.provider` sets a single preferred provider; `session.executionProviders`
  lists an ordered chain and wins over the shorthand.

## Build layout

- Shared C++ and the Nitro-generated spec glue live in the package source; platform
  Kotlin/Swift glue is generated under `nitrogen/generated/`.
- Third-party codec sources in the package are vendored build inputs; tests,
  benchmarks and oracle fixtures are excluded from the published tarball (see the
  release checklist).
