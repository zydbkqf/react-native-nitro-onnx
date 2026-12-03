# P5 scope and interface draft

This is a design draft, not an implementation plan for a `ModelObject`. P5
keeps the four public objects and extracts only the state and invocation rules
they already share. The order below is deliberate: the frame contract is cheap
and hard to change later, batch depends on a stable session rule, and a broad
refactor before batch would be rewritten by batch.

## Goals

1. Freeze the native frame contract, including ownership, orientation and YUV
   metadata, so a future camera module never has to route pixels through
   JavaScript.
2. Make inference invocation consistent: one load/replace/unload rule, one
   session run rule, one output lifetime rule, one plan cache.
3. Batch face recognition, then whole-image embeddings. OCR recognition batching
   is explicitly out of scope.

## Non-goals

- A unified `ModelObject` or a shared detector/OCR/segmenter/embedding engine.
- Camera capture, platform lock management, or an end-to-end camera pipeline.
- OCR recognition batching and dynamic micro-batching across JavaScript calls.
- New embedding or detection models.
- Rotation implementation. P5 defines the metadata and rejection rule only.

## Interface draft

### Frame contract

`NativeImage` already carries a view and an owner. P5 adds metadata beside it
rather than redefining the pixels:

```cpp
enum class FrameOrientation : std::uint8_t {
  Up = 0,
  UpMirrored,
  Rotate90,
  Rotate90Mirrored,
  Rotate180,
  Rotate180Mirrored,
  Rotate270,
  Rotate270Mirrored,
};

struct FrameInfo {
  std::shared_ptr<NativeImage> image;
  // Required when the image is I420/NV12/NV21, ignored otherwise.
  std::optional<YuvMatrix> colorMatrix;
  FrameOrientation orientation = FrameOrientation::Up;
  std::uint64_t timestampNs = 0;
  std::uint32_t sequence = 0;
};
```

Rules:

- `image` and its owner stay alive until the consuming call returns. An
  asynchronous consumer holds the `shared_ptr`, not a raw view.
- A platform owner such as CVPixelBuffer or AHardwareBuffer is responsible for
  retaining and unlocking; the view must not change or unlock during a call.
- A non-`Up` orientation is rejected until rotation lands. Silently reading a
  rotated buffer is worse than an explicit error.
- Subsampled formats require `colorMatrix`; no inference from platform defaults.
- The native entry point consumes `FrameInfo` directly. The existing
  `HybridImageSpec` + ArrayBuffer path stays for JavaScript callers only.

### Session invocation

```cpp
class SessionInvoker {
 public:
  explicit SessionInvoker(std::shared_ptr<session::NativeSession> session);

  // Serialized by default: one in-flight Run per session. Returns tensors owned
  // by the session and valid only until the next call on this invoker.
  core::NativeResult<std::vector<core::Tensor>> run(
      const std::vector<core::TensorView>& views,
      const std::vector<std::string>& outputNames);
};
```

Rules:

- Default is one in-flight `Run` per session. CPU EP tolerates concurrency, but
  NNAPI, QNN and CoreML do not all guarantee it. Throughput comes from batch and
  queues; multiple sessions are the explicit way to run in parallel.
- Outputs are decoded or copied before `run` returns to the caller. No
  `core::Tensor` crosses an `await`.
- Input names and shapes are validated once at load, not on every frame.
- An optional per-provider concurrency flag can come later, backed by tests for
  each EP; P5 does not expose it.

### Model slot

Internal template, not a public type:

```cpp
template <typename Engine>
class ModelSlot {
 public:
  State state() const;
  std::shared_ptr<Engine> acquire() const;
  void beginLoad();                 // generation++
  bool install(std::shared_ptr<Engine>, std::uint64_t generation);
  void unload();
};
```

Rules:

- Install only succeeds for the current generation and only after the engine is
  fully constructed. A failed load leaves the previous engine active.
- In-flight calls hold `shared_ptr<Engine>`; `unload()` drops the slot's
  reference and the call finishes on the old engine.
- All five objects use this slot instead of their own generation counters.

### Plan cache and scratch

- Cache `PreprocessPlan` by `(source width, height, format, crop, output
  options)` inside the engine. Plan compilation is already cheap and stateless
  after compile; duplicate compiles per frame are the waste.
- A `TensorBuffer` is allocated per in-flight call, not per engine. Reusing a
  single engine-level scratch buffer races under concurrent calls.
- Detector-sized buffers may use a small free list keyed by shape; face-sized
  buffers do not need one until measurement says otherwise.

### Batch

Native config addition:

```cpp
struct BatchOptions {
  std::int32_t maxBatchSize = 8;  // 1 disables batching
};
```

Rules:

- Face input becomes one `[N, 3, H, W]` buffer; alignment writes each face at
  its batch offset, then one `run`.
- At load, a fixed batch dimension of 1 disables batching automatically; `-1`
  or a dimension greater than 1 enables it. Do not fail a model just because it
  cannot batch.
- `N > maxBatchSize` is split into chunks of at most `maxBatchSize`.
- Output must be rank 2 with first dimension equal to the chunk size. A runtime
  failure is reported, never silently retried one face at a time.
- The JavaScript API does not change: `FaceRecognizer.recognize*` still returns
  `Embedding[]`. `ImageEmbedder` may later gain a multi-image overload; it is not
  part of P5.5.

## Task split

| Task | Deliverable | Acceptance |
| --- | --- | --- |
| P5.1 Frame contract | `FrameInfo`, native entry signature, header rules | Owner refcount reaches zero only after an async consumer finishes; a three-plane padded frame preprocesses correctly; missing YUV matrix and non-`Up` orientation are rejected |
| P5.2 SessionInvoker | Serialized invocation wrapper | Concurrent callers all complete but never overlap inside `run`; output lifetime test proves no tensor survives the call |
| P5.3 ModelSlot | Internal slot and five call sites migrated | Failed load keeps the old model; unload during inference completes on the old engine; generation races are covered by tests |
| P5.4 Plan cache | Keyed plan cache and per-call scratch | Repeated frames compile once; concurrent calls use distinct buffers |
| P5.5 Face batch | Batch path with preflight and chunking | 3 and 8 faces beat the loop in median latency; peak memory stays bounded; batch-dim-1 models fall back cleanly |
| P5.6 Docs | Contract and limits in README | Serialization default, batch limits and frame ownership are stated where users look |

## Ordering

P5.1 → P5.2 → P5.3 → P5.4 → P5.5 → P5.6.

`SessionInvoker` comes before `ModelSlot` because batch and the serialization
rule shape how engines are acquired. P5.1 stays independent and can land first.
