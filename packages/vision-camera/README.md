# @react-native-nitro-onnx/vision-camera

Feeds camera frames into the native Vision pipeline. JavaScript holds a
`CameraFrame` handle, never pixels — which is the whole reason the work runs
through `setPipeline` instead of a JS `processor(frame)`.

## Requirements

`react-native-nitro-modules` >= 0.37.0. `CameraView` exposes a view-level callback
(`onFrame`), and the generated view spec relies on the callback support that
version introduced; the other packages keep the 0.35.8 floor.

Frames carry `frameRotation` and `colorMatrix` themselves, declared by the capture
adapter (CameraX's 8-bit `YUV_420_888` is BT.601 limited; on iOS the matrix and
range come from the `CVPixelBuffer` attachments). Stages therefore receive both
without the pipeline naming them.

## Execution provider warning

The camera stages run the detector model configured in
[`@react-native-nitro-onnx/vision`](../vision/README.md). If that model uses a
non-CPU EP (`qnn`, `nnapi`, `xnnpack`, `coreml`), the same caveat applies: an EP
may reject dynamic-shape / quantized operators and fall back to CPU, and a QNN
sub-graph that reaches the HTP can fail at prepare/execute and corrupt the backend
heap, killing the app (SIGABRT/SIGSEGV) — these native crashes are **not**
converted to a JS error. Camera framing also exercises the model continuously at
frame rate, so a crash or per-frame overhead shows up fast. **Before shipping a
non-CPU camera pipeline, verify on the target device**: real camera frames, warm
up once, steady-state FPS/latency, output accuracy versus the CPU baseline, and
no crash over a long live session. Keep CPU if the EP partitions nothing, slows
the frame loop, or crashes.

## The native pipeline

```ts
import { getOnnxVision } from "@react-native-nitro-onnx/vision";
import {
  getVisionCamera,
  parsePipelineFrame,
} from "@react-native-nitro-onnx/vision-camera";

const vision = getOnnxVision();
const detector = vision.createDetector();
await detector.loadFromFile(modelPath, { type: "yolo", labels });

const camera = getVisionCamera({ framePolicy: "latest", maxFps: 30 });

// Assembly in JS, execution in native. `stageHandle` names the stage of the
// model loaded right now — it is 0 before load, and a reload returns a new one;
// `context` is a static seed copied into every frame's own map.
camera.setPipeline([
  {
    stageHandle: detector.stageHandle,
    context: { outputs: ["detections"] },
  },
]);

// One argument: the whole frame as a single buffer. Meta, overlay primitives,
// the text lines and the tensors live in its sections, so nothing is parsed twice
// and no frame can be paired with another frame's bytes.
camera.setResultListener((frame) => {
  const result = parsePipelineFrame(frame);
  if (!result) {
    // Wrong magic or wrong version: refused rather than read at wrong offsets.
    return;
  }
  if (result.status === "completed") {
    for (const box of result.detections) draw(box);
  } else if (result.error) {
    // `code` is an Error::Code name, not an ordinal.
    console.warn(result.error.code, result.error.message);
  }
});

camera.start();
```

`start()` only registers consumption of frames; capture stays with the host app.
`stop()` ends consumption synchronously — it does not wait for the frame running
right now, `release()` is what waits.

### Why not `processor(frame)`?

A `CameraFrame` carries metadata and a lifetime, no pixel accessor: the pixels
never enter JS. `setProcessor` still exists, but only for work that needs nothing
but the metadata (counters, logging, timing). A model call cannot go through it,
and while a pipeline is installed the processor is not called at all — a frame
runs the chain or is refused, never both.

### Stage contract

- **`context`** — static parameters for that stage. Merged into a fresh map per
  frame, values copied, so a stage that appends to an array gets this frame's
  array and the assembled seed stays untouched. The map is shared, so a later
  stage overwrites an earlier key; namespace stage config (`detector.threshold`,
  `ocr.threshold`) instead of relying on merge order. `null` is a value, not a
  missing key: it survives the jump to native.
- **`outputs: string[]`** — which result keys travel back to the listener. Declared
  once, stripped from the seed before any stage sees the map. Keys not listed do
  not leave native.
- **Result slot** — depth 1, newest wins. Native never blocks on a slow listener;
  a result replaced before it was taken is counted in `stats.resultDropped`.
  With the listener serialized behind the frame loop this stays 0, and the slot
  only matters when the JS side stalls.
- **`status`** — `completed`, `noPipeline`, `stageMissing`, `stageFailed`,
  `frameUnavailable`. `stageIndex` is the stage that stopped the frame, `-1` when
  nothing did.
- **`error`** — only for `stageFailed` / `stageMissing`, `{ code, message }`.
  `code` is `core::Error::Code` by name (`InvalidArgument`, `InferenceFailed`,
  `OutOfMemory`, …); an unknown value degrades to `"Unknown"` instead of forcing
  JS to read a number.
- **Model snapshot** — assembly resolves each handle to the model loaded at that
  moment. The installed pipeline keeps running that model: `loadFromFile` again
  produces a new handle and you install a new pipeline to switch, while `unload()`
  leaves the old model alive for the frames already in flight. Installing a
  handle that no longer exists (never loaded, or an object that was disposed)
  makes every frame report `stageMissing` with `stageCount` intact; a partial
  chain is never run, because its result would look complete and be wrong.
- **`outputs` vs overlay** — `outputs` only decides what leaves native. Native
  drawing reads the whole frame, so `outputs: ["embedding"]` still paints the
  detections the detector found.

### JS function stages

A JS function can sit between native stages, for the rules a model cannot express:
filtering detections, gating on a state machine, rewriting `context` for the next
stage.

```ts
import { jsStage } from "@react-native-nitro-onnx/vision-camera";

const business = jsStage((context) => ({
  ...context,
  detections: context.detections?.filter((d) => d.score > 0.6) ?? [],
}));

view.pipeline = [
  { stageHandle: detector.stageHandle, context: {} },
  { stageHandle: business.stageHandle, context: {} },
  { stageHandle: ocr.stageHandle, context: { threshold: 0.5 } },
];

// Unmount: the handle stops resolving, an installed pipeline keeps its own copy.
business.release();
```

What it guarantees, and what it deliberately does not:

- **Context only, no pixels.** The function receives a copy of the frame's
  context map and returns the map the following stages read; `undefined` keeps
  the map unchanged. The image never reaches JS, so `ImageProxy` / `PixelBuffer`
  lifetimes stay native.
- **One frame, bounded wait.** The call blocks that frame until the function
  returns or `timeoutMs` (default 100 ms) expires; the stages after it inherit
  the latency. Frames arriving meanwhile are dropped by `maxInFlight` / the frame
  policy — there is no JS queue to pile up.
- **`stageFailed` with `Timeout`** when the function does not answer in time, and
  with `Cancelled` when this camera's `stop()` (or its controller `release()`)
  withdraws the frame while it waits. Cancellation is per camera and covers the
  whole frame: the generation is frozen when the frame starts, so a `stop()` that
  lands while an earlier native stage is still working also cancels the JS stage
  that comes after it — and a stage that is already cancelled never reaches the
  JS runtime at all. Stopping another `CameraView` does not touch this frame. The late result is discarded,
  and `release()` cancels too instead of leaving the worker to sit out the
  timeout.
- **One outstanding callback.** A stage dispatches at most one function call at a
  time. Timing a frame out does not free the slot, because the callback is still
  queued in the JS runtime; it frees when the callback actually returns. Until
  then frames fail immediately with `Timeout` rather than queueing more work
  behind a runtime that is already behind, so a slow JS function costs frames,
  never memory.
- **Per-frame isolation.** Every call gets its own map; nothing is shared between
  frames, so a function cannot leak a value into the next one.
- **Pipeline snapshots.** Installing a pipeline keeps the function alive for that
  snapshot; `release()` only removes the handle, the same rule as native stages.
- **A throwing function is logged**, and the frame continues with the context it
  had instead of turning every following frame into `stageFailed`.
- **`outputs` still applies.** Keys the function adds travel back only if they are
  listed, exactly like keys a native stage writes.

Only a `void` JS function can be called from the pipeline thread: Nitro wraps
that shape into an async callback that hops to the JS thread, while a function
with a return value stays bound to the JS thread. `jsStage()` hides that, so the
user-facing signature stays `(context) => context`.

Five stages exist today, each one an adapter over a model object:

| Stage | Reads | Writes | Value shape |
| --- | --- | --- | --- |
| `Detector` | — | `detections`, `imageWidth`, `imageHeight` | `{ classId, score, x0, y0, x1, y1, quad?, keypoints? }` |
| `Ocr` | `detections` | `text` | `{ text, score, x0, y0, x1, y1, rotation }` (one per line) |
| `Segmenter` | — | `segments` | `{ classId, score, x0, y0, x1, y1, width, height, mask }` |
| `FaceRecognizer` | `detections` | `faces` + payload `faces` | `{ classId, score, x0, y0, x1, y1, embeddingRow }` |
| `ImageEmbedder` | — | payload `embedding` | tensor (no JSON entry) |

`segments[].mask` is **base64** of a `width × height` byte array: JSON has no byte
type, and a 512×512 mask is 262,144 numbers as a plain array versus 350 kB as
base64. Lower `maxMaskExtent` on the segmenter (128×128 → 22 kB) if that is too
much per frame; it is the only lever. A mask that fails to decode or whose
length does not match `width × height` is dropped whole — half a mask is worse
than none.

`faces[]` carries the box and a **row index**, not the vector itself: the
embedding is a tensor beside the JSON (see below). `embeddingRow` is the row of
`faces[i]` in the `faces` payload; `-1` means that face has no usable vector (it
failed, or its dimension differs from the first one — a ragged set is never
truncated to fit). With no payload sink every row is `-1`: the JSON never claims
a row that does not exist.

### Tensors are sections of the frame

Anything that is a dense array of floats is a section in the same buffer, keyed
by name, never JSON:

```ts
import { payloadFloats, payloadRow } from "@react-native-nitro-onnx/vision-camera";

camera.setResultListener((frame) => {
  const result = parsePipelineFrame(frame);
  if (!result) return;
  const faces = result.payloads.faces;
  for (const face of result.context.faces ?? []) {
    if (face.embeddingRow < 0 || !faces) continue;
    const vector = payloadRow(faces, face.embeddingRow); // Float32Array view
  }
  const whole = result.payloads.embedding;
  if (whole) compare(payloadFloats(whole));
});
```

- `TensorPayload = { dtype, rows, dims, data: ArrayBufferView }`. `dtype` is
  `float32` (little-endian, row-major) or `uint8` (one byte per pixel), and `data`
  is a view over the frame buffer — nothing is copied.
- The view is valid as long as the caller holds the frame. Handing it to another
  thread or keeping it past the callback means reading a buffer the native side
  may have handed back; copy then.
- `result.text` and `result.detections` are the decoded lines/boxes, and
  `result.context` keeps them under `text` / `detections` in the flat shape the
  old JSON used, so existing readers do not need a second code path.
- `segments` masks ride as `dtype: 'uint8'`: each JSON item has `width/height`
  and `maskRow` (`-1` when that mask was ragged or missing). A missing mask is
  never truncated — a truncated mask is a wrong value.

```ts
const mask = payloadByteRow(findPayload(payloads, "segments")!, segment.maskRow);
```
- `result.payloadKeys` says which tensors this frame produced. A missing key is
  normal (no faces, no vector); a key listed but absent from `payloads` is a bug.
- Tensors are native-allocated and owning on both platforms, so the callback may
  hold them past the frame.
- `outputs` filters tensors by the same rule as context keys: a tensor nobody
  declared does not leave native.

Installing the OCR stage
without a detector in front fails that frame with `InvalidArgument` instead of
guessing a region, so a wrong pipeline says so on the first frame rather than
quietly returning one line of garbage.

```ts
const ocr = vision.createOcr();
await ocr.loadFromFile(recModelPath, { charset });
camera.setPipeline([
  { stageHandle: detector.stageHandle, context: { outputs: ["detections", "text"] } },
  { stageHandle: ocr.stageHandle, context: {} },
]);
```

The camera package has no stage-specific code path: any subset in any order works,
and a stage that needs a key nobody wrote fails that frame instead of guessing.

## The CameraView component

`CameraView` is a Nitro HybridView: it owns the controller, opens the capture
session, feeds every frame through `pipeline` and draws the overlay that came back
with the last result. Nothing per-frame crosses JavaScript.

```tsx
<CameraView
  active={running}
  pipeline={[
    { stageHandle: detector.stageHandle, context: { outputs: ["detections"] } },
  ]}
  onFrame={(frame) => console.log(parsePipelineFrame(frame)?.status)}
  style={{ flex: 1 }}
/>
```

- Sizing follows one rule: pin a single side (`width` or `height`) and the
  other side takes `previewAspectRatio` (default `3 / 4`, the upright sensor),
  so the picture fills the box with no bars. Give both sides, or `aspectRatio`
  plus a side, and the picture is contained inside that box instead. The ratio
  tracks how the phone is held: `3 / 4` upright, `4 / 3` sideways — holding it
  sideways with the default leaves bars top and bottom until you pass `4 / 3`.
- `active` is the only switch; mounting does not start the camera by itself.
- The host owns the `CAMERA` permission: the view never requests it. Without it
  the session is not opened (Android logs `camera permission not granted`);
  request it first, then flip `active` false → true to open the session.
- `pipeline` is replaced as a whole; the controller underneath runs with the
  defaults (`latest`, 30 fps, 2 in flight) and is configured once on mount.
  A change is installed immediately, even while the capture session is still
  binding: pipeline and capture are independent lifetimes.
- The overlay is always drawn: the primitives are derived from the result and
  rendered natively, there is no switch to hide them.
- `onFrame` carries the same buffer `setResultListener` receives, tensors and
  overlay included.
- The result slot belongs to the view while it is mounted. `getController()` is
  the escape hatch for `stats` or a processor; `setResultListener` on it would
  fight the view, so it is deliberately not the recommended path.
- The controller lives exactly as long as the view: Android disposes it in
  `onDropView()` and iOS releases it with the view's `deinit`. A reference kept
  past unmount is dead — do not cache it.
- The overlay is derived natively from the result context (`overlay::describe`);
  the JSON gains an `overlay: [{kind, points, score, classId}]` array whose points
  are **source pixels**. `kind` is `rect`, `polygon`, `line` or `point`; there is
  no text primitive on purpose. A recognised line arrives as its rect and its
  string stays in the result context, because font, size and anchor are choices
  only the app can make. The view maps the geometry with the preview's own
  cover/rotation matrix.
- One process has one capture session: calling the headless `start()` while a
  `CameraView` is mounted throws instead of opening a second binding.
- The preview is a `TextureView` whose surface goes straight into the `Preview`
  use case. The camera writes the sensor buffer unrotated, so the view applies a
  texture transform that turns it upright and letterboxes it to the sensor
  aspect; the overlay is mapped onto that same rectangle, which is why the boxes
  stay on what the operator sees. The angle comes from the orientation sensor,
  not from the window: a host that locks the activity to portrait keeps
  `Display.rotation` at 0 while the operator holds the phone sideways. Image analysis is bound at `4:3` for the same
  reason — a different crop would shift every box. `PreviewView` is deliberately
  not used: on some devices its internal surface pipeline never completed the
  request, and the session configuration timed out.
- `zoom` sets the lens ratio (`CameraControl.setZoomRatio` / `videoZoomFactor`),
  clamped to what the device reports; read `getMaxZoom()` before building a
  slider. A native pinch works without JS: the gesture updates the lens and the
  internal ratio directly, and a new `zoom` value wins over it on the next prop
  update.
- A single tap focuses and meters exposure where you tapped. Pass
  `tapToFocus={false}` when JS owns the gesture, and call
  `ref.current.focusAt(x, y)` with view coordinates 0..1 instead.

```tsx
const ref = useRef<HybridView<CameraViewProps, CameraViewMethods>>(null);
<CameraView hybridRef={callback((v) => { ref.current = v })} active zoom={2} />
```

### Saving the frame you just confirmed

The overlay tells the operator what the pipeline read, so the useful artifact is
not a fresh sensor still: it is the very pixels that overlay described. While a
result is being produced, the controller copies that frame out natively, and the
copy outlives the frame's deadline and leaving the camera.

```tsx
const controller = ref.current?.getController();
// The result whose text the operator confirmed: use its sequence.
const jpeg = controller?.captureFrame(sequence); // ArrayBuffer, upright JPEG
// Only one thing on screen? Ask for the newest result instead.
const latest = controller?.captureLastFrame();
```

- The stored pixels are preview resolution, not a full-resolution shot. That is
  the point: what the operator verified is what gets stored, so the saved image
  and the overlay's text always agree.
- **No overlay is burned in.** Frames and OCR text are not drawn into the JPEG.
- The slot is updated **only by a frame that produced a result**. A failed stage,
  an expired frame, or a run without a pipeline leaves the previous snapshot
  alone, so the image can never disagree with the text on screen.
- The last **4** results are kept, keyed by `sequence`. Results reach JS through
  an asynchronous UI queue, so by the time a text is tapped the native side may
  already be one or two frames ahead; `captureFrame(sequence)` returns the frame
  that produced that result, not whatever happens to be newest. Keep the
  sequence from `onResult` next to the text you render.
- A frame leaves the ring only once its JPEG has been handed back: if encoding
  fails, calling again with the same sequence retries instead of reporting "no
  such frame". A sequence is reserved for the duration of one capture, so two
  concurrent calls for the same frame cannot both succeed — the second is
  rejected, not duplicated. A reserved frame is also never evicted by a newer
  result, so a slow encode cannot turn its own retry into "no such frame"; when
  all four slots are mid-capture the arriving frame is the one dropped. After a
  successful take, the same sequence throws —
  no silent duplicate — and so does a sequence older than the 4 results the ring
  holds. Take the bytes, then stop the camera: the answer is already owned by you
  and no longer depends on the session.
- Rotations and mirroring travel as metadata and are applied once while encoding,
  so the JPEG is upright without a second decode/encode pass.
- The pipeline worker pays one ~1 MB memcpy per result frame. If that ever
  matters, raise the analysis resolution's budget consciously: it is bounded by
  the frame size, not by frame rate.

- On iOS the pod links `AVFoundation` and `UIKit`; the app still needs
  `NSCameraUsageDescription` (see the Info.plist section).

## What is implemented

| Piece | State |
| --- | --- |
| `CameraView` (spec, Android/iOS implementations, JS wrapper) | available |
| Overlay (`overlay::describe` + native renderers) | available |
| `FrameScheduler` — `latest` / `none`, FPS gate, bounded queue, deadline | available |
| `CameraFrame` — handle lifetime, idempotent `close()`, expiry | available |
| Android adapter (CameraX `ImageProxy` → lease) | available |
| iOS adapter (`CVPixelBuffer` → lease) | available |
| Native pipeline (`setPipeline` + `setResultListener`, 19 stats, tensor payloads) | available |
| Latency distribution (P50/P95/P99, measurement window) | available |
| Snapshot of the last analysed frame (`captureLastFrame`, JPEG, no overlay) | available |
| Processor task / double-layer Promise observation | available, debug-only, superseded by the pipeline |
| Nitrogen binding (`HybridVisionCamera` + `HybridCameraFrame`) | generated; Kotlin on Android, Swift on iOS |

The shared `FrameScheduler` / `CameraFrame` C++ is an **internal library**, not a
hybrid object: the hybrid objects are platform-native (Kotlin / Swift) because
frame capture is platform-native. They reach the scheduler through a thin JNI
(on Android) / ObjC++ (on iOS) shim, so the tested scheduling logic is not
reimplemented per platform.

The frame contract itself lives in `@react-native-nitro-onnx/vision`
(`frame_source.hpp`): this package never redefines `IFrameLease` or `FrameAccess`.

## The app must also install vision

This package links against `@react-native-nitro-onnx/vision` — the frame contract,
the stage registry and the pixel kernels — through that package's prefab package,
so there is exactly one stage table per process. React Native autolinking only
walks the app's *direct* dependencies, so the transitive install is not enough:

```json
{
  "dependencies": {
    "@react-native-nitro-onnx/core": "0.3.18",
    "@react-native-nitro-onnx/vision": "0.3.18",
    "@react-native-nitro-onnx/vision-camera": "0.3.18"
  }
}
```

Without the `vision` entry the Android build stops at a readable `GradleException`
instead of linking against a `.so` that is never packaged. The `core` entry has the
same reason: `libNitroOnnxCore.so` is produced by `core`'s own Gradle module and
linked through its prefab package, and autolinking only walks direct dependencies.

The versions are exact on purpose. `libNitroOnnxCore.so` is a runtime dependency,
so a range that resolves two copies puts both libraries in the same process and the
later one wins; `JNI_OnLoad` compares the version compiled into this binary with
the one the loaded library reports and logs (debug builds trap) when they differ.

## Android manifest

The library contributes `android.permission.CAMERA` and, with `required="false"`,
`android.hardware.camera`, `camera.any`, `camera.front`, `camera.autofocus`,
`camera.flash`, `camera.capability.manual_focus`. Nothing here filters devices:
apps that genuinely need one of these should declare it themselves with
`required="true"`, and `camera.any` is the better base if front-only devices must
stay installable.

## iOS Info.plist

A pod cannot write the host app's `Info.plist`, so the app has to declare the
usage strings itself. Accessing the camera without
`NSCameraUsageDescription` crashes on iOS and fails App Store review:

```xml
<key>NSCameraUsageDescription</key>
<string>Camera frames are analyzed on device.</string>
```

Add `NSMicrophoneUsageDescription` only if the host records audio — this package
never touches the microphone.

## Build the host tests

```bash
cmake -S packages/vision-camera -B packages/vision-camera/build-vision-camera \
  -DNITRO_ONNX_VISION_CAMERA_BUILD_PIPELINE_TESTS=ON \
  -DNITRO_NITRO_MODULES_CPP_DIR=node_modules/react-native-nitro-modules/cpp
cmake --build packages/vision-camera/build-vision-camera -j8
./packages/vision-camera/build-vision-camera/nitro_onnx_vision_camera_scheduler_tests
./packages/vision-camera/build-vision-camera/nitro_onnx_vision_camera_pipeline_tests
./packages/vision-camera/build-vision-camera/nitro_onnx_vision_camera_bridge_tests
```

The bridge target needs `react-native-nitro-modules` sources only (for `AnyMap`),
not a device.

## Reading `stats`

The first fourteen counters are **lifetime totals** — `start()` does not clear
them, because "this camera dropped 400 frames since it was created" should not
change depending on when you asked. The last five describe the **current
measurement window** and are cleared by every `start()`: a P95 that mixes two
runs on different models describes neither of them.

```ts
import { completedPerSecond, elapsedPercentilesMs } from "@react-native-nitro-onnx/vision-camera";

const fps = completedPerSecond(camera.stats);          // NaN before start(), not 0
const percentiles = elapsedPercentilesMs(camera.stats); // undefined until a frame ran
```

Latency is bucketed by powers of two from 1 µs to 1.07 s, so a percentile is
reported as the bucket's **upper edge**: `p95 = 16` ms reads "95 % of frames
finished within 16 ms". Over-reporting is deliberate — an optimistic P95 hides
the frames that miss the deadline.

`windowNs` is 0 before the first `start()` and again immediately after one, which
is why `completedPerSecond` returns `NaN` there: showing 0 fps would read as
"the pipeline is stalled" when the truth is "the clock has not started".

## Dropping frames is the point

`admit()` runs before the adapter retains anything, so a frame refused by the
FPS gate or by backpressure costs no platform buffer. `latest` only ever gives
up a *queued* frame — never the one already running. Frames that arrive with no
pipeline installed are counted in `stats.droppedNoPipeline` rather than queued
forever.
