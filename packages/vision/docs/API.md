# Public API Reference

`@react-native-nitro-onnx/vision` exposes one module entry and five task objects.
Pixels stay native; JavaScript hands a path or `ArrayBuffer` in and receives plain
result structs out.

- Source of truth: [`src/specs/OnnxVision.nitro.ts`](../src/specs/OnnxVision.nitro.ts)
- Compatibility rules: [`API_COMPATIBILITY.md`](./API_COMPATIBILITY.md)
- Internal layout: [`ARCHITECTURE.md`](./ARCHITECTURE.md)

## Entry

### `getOnnxVision(): OnnxVision`

Creates the shared Nitro module. Every task object, quad factory and decoder hangs
off this handle.

```ts
import { getOnnxVision } from "@react-native-nitro-onnx/vision";

const vision = getOnnxVision();
```

### `OnnxVision`

| Member | Kind | Signature |
| --- | --- | --- |
| `createDetector()` | factory | `(): Detector` |
| `createSegmenter()` | factory | `(): Segmenter` |
| `createOcr()` | factory | `(): Ocr` |
| `createImageEmbedder()` | factory | `(): ImageEmbedder` |
| `createFaceRecognizer()` | factory | `(): FaceRecognizer` |
| `createQuad(points)` | factory | `(points: Point[]): Quad` |
| `createQuadFromBox(box, origin?)` | factory | `(box: Box, origin?: BoxOrigin): Quad` |
| `decodeFromFile(path)` | async | `(path: string): Promise<Image>` |
| `decodeFromBytes(bytes)` | async | `(bytes: ArrayBuffer): Promise<Image>` |
| `rectifyDocument(image, quad, options?)` | async | `(image: Image, quad: Quad, options?: RectifyOptions): Promise<Image>` |
| `version` | readonly | `string` |

`createQuad` requires exactly four finite points with non-zero area.
`createQuadFromBox` validates the same after the float cast.

## Lifecycle rules

- Each task object owns its ORT session, preprocessing plan and label/charset
  table.
- `loadFromFile` / `loadFromBytes` parse the model and compile the plan off the
  JS thread. A task that has not loaded rejects inference instead of allocating
  scratch for a model that cannot run.
- Calling a load again swaps the model atomically. An inference already running
  keeps the session it started with. A failed reload leaves the previously serving
  model active.
- `unload()` drops the loaded model (and, for OCR, the classifier) and returns
  the object to `idle`. An in-flight call finishes on its snapshot; it cannot
  dangle after unload.
- State machine: `idle → loading → ready`, or `idle → loading → failed`. A
  failed load keeps the old model when one was already serving.

### `DetectorState`

`"idle" | "loading" | "ready" | "failed"`

## Task objects

### `Detector`

One detection model. Decoders: `yolo`, `paddle-db`, `document-quad`,
`document-mask`, `blazeface`, `movenet`.

| Member | Signature |
| --- | --- |
| `loadFromFile(path, config?)` | `(path: string, config?: DetectorConfig): Promise<void>` |
| `loadFromBytes(bytes, config?)` | `(bytes: ArrayBuffer, config?: DetectorConfig): Promise<void>` |
| `unload()` | `(): void` |
| `state` | `readonly DetectorState` |
| `labels` | `readonly string[]` |
| `detectFromFile(path, options?)` | `(path: string, options?: DetectOptions): Promise<Detection[]>` |
| `detectFromBytes(bytes, options?)` | `(bytes: ArrayBuffer, options?: DetectOptions): Promise<Detection[]>` |
| `detectImage(image, options?)` | `(image: Image, options?: DetectOptions): Promise<Detection[]>` |

### `Segmenter`

Instance segmentation (YOLOv8/v11-seg): boxes plus per-instance cropped masks.

| Member | Signature |
| --- | --- |
| `loadFromFile(path, config?)` | `(path: string, config?: SegmenterConfig): Promise<void>` |
| `loadFromBytes(bytes, config?)` | `(bytes: ArrayBuffer, config?: SegmenterConfig): Promise<void>` |
| `unload()` | `(): void` |
| `state` | `readonly DetectorState` |
| `segmentImage(image, options?)` | `(image: Image, options?: SegmentOptions): Promise<Segmentation[]>` |
| `segmentFromFile(path, options?)` | `(path: string, options?: SegmentOptions): Promise<Segmentation[]>` |
| `segmentFromBytes(bytes, options?)` | `(bytes: ArrayBuffer, options?: SegmentOptions): Promise<Segmentation[]>` |

### `Ocr`

Recognition-only OCR. Text detection is the caller's job: pass boxes from a
detector or user-supplied regions. An optional 0/180° classifier runs per crop
before recognition.

| Member | Signature |
| --- | --- |
| `loadFromFile(path, config?)` | `(path: string, config?: OcrConfig): Promise<void>` |
| `loadFromBytes(bytes, config?)` | `(bytes: ArrayBuffer, config?: OcrConfig): Promise<void>` |
| `loadClassifierFromFile(path, config?)` | `(path: string, config?: OcrClassifierConfig): Promise<void>` |
| `loadClassifierFromBytes(bytes, config?)` | `(bytes: ArrayBuffer, config?: OcrClassifierConfig): Promise<void>` |
| `unload()` | `(): void` |
| `state` | `readonly DetectorState` |
| `classifierState` | `readonly DetectorState` |
| `charset` | `readonly string[]` |
| `classifierLabels` | `readonly string[]` |
| `recognizeImage(image, boxes)` | `(image: Image, boxes: TextRegion[]): Promise<TextLine[]>` |

There is no file/bytes recognition entry: detection boxes are expected to come
from a `Detector`, so the detector and recognizer share one decoded `Image`.

### `ImageEmbedder`

Generic image-to-vector model: ResNet, CLIP vision tower, ArcFace backbone.
Matching, thresholds and galleries stay in JavaScript; this layer returns
vectors only.

| Member | Signature |
| --- | --- |
| `loadFromFile(path, config?)` | `(path: string, config?: EmbedderConfig): Promise<void>` |
| `loadFromBytes(bytes, config?)` | `(bytes: ArrayBuffer, config?: EmbedderConfig): Promise<void>` |
| `unload()` | `(): void` |
| `state` | `readonly DetectorState` |
| `dimensions` | `readonly number` |
| `embedImage(image)` | `(image: Image): Promise<Embedding>` |
| `embedImages(images)` | `(images: Image[]): Promise<Embedding[]>` |
| `embedFromFile(path)` | `(path: string): Promise<Embedding>` |
| `embedFromBytes(bytes)` | `(bytes: ArrayBuffer): Promise<Embedding>` |

`embedImages` requires a model that declares a dynamic batch dimension; a fixed
batch model rejects the call even for a one-element list.

### `FaceRecognizer`

Face embedding with five-point similarity alignment to the ArcFace template, or
box-only scaling as fallback.

| Member | Signature |
| --- | --- |
| `loadFromFile(path, config?)` | `(path: string, config?: FaceRecognizerConfig): Promise<void>` |
| `loadFromBytes(bytes, config?)` | `(bytes: ArrayBuffer, config?: FaceRecognizerConfig): Promise<void>` |
| `unload()` | `(): void` |
| `state` | `readonly DetectorState` |
| `dimensions` | `readonly number` |
| `recognizeImage(image, faces)` | `(image: Image, faces: FaceRegion[]): Promise<Embedding[]>` |
| `recognizeFromFile(path, faces)` | `(path: string, faces: FaceRegion[]): Promise<Embedding[]>` |
| `recognizeFromBytes(bytes, faces)` | `(bytes: ArrayBuffer, faces: FaceRegion[]): Promise<Embedding[]>` |

## Data types

### Images and pixels

- `ImageSpec`: `{ width: number; height: number; format: PixelFormat }`
- `Image`: native-owned decoded image. `readonly width`, `height`, `format`,
  `planeCount`; `toArrayBuffer(): ArrayBuffer` copies a tight-packed pixel buffer.
- `PixelFormat`: `"gray8" | "rgb888" | "bgr888" | "rgba8888" | "bgra8888" |
  "i420" | "nv12" | "nv21"`. YUV formats are source-only.

### Geometry

- `Point`: `{ x: number; y: number }`
- `Box`: `{ x: number; y: number; width: number; height: number }`
- `BoxOrigin`: `"top-left" | "center"`
- `Quad`: four corners in source pixels, ordered top-left, top-right,
  bottom-right, bottom-left. Accessors `p0..p3`; `x0..y3` are compatibility
  aliases. `toBox(origin?): Box`.

### Detection results

- `Detection`: `{ classId, label, score, x0, y0, x1, y1, quad?, keypoints? }`
  Boxes are mapped back through crop and letterbox into source-image space.
- `Keypoint`: `{ x, y, score, name }`.
- `Segmentation`: `{ classId, label, score, x0, y0, x1, y1, maskWidth,
  maskHeight, mask }`. `mask` is one byte per pixel (255 inside, 0 outside),
  local to the box top-left; scale mask pixels by `box.width / maskWidth` when
  overlaying.
- `TextRegion`: `{ x0, y0, x1, y1, quad? }`. When `quad` is present,
  recognition warps the quad instead of the axis-aligned box.
- `TextLine`: `{ text, score, box, rotation }`. `rotation` is `0` or `180`.
- `Embedding`: `{ dimensions: number; data: ArrayBuffer }`; Float32, row-major,
  L2-normalized unless `output.normalize` is false. Never empty, NaN or Inf.

### Configuration types

`DetectorConfig`, `DetectorInput`, `DetectOptions`, `SegmenterConfig`,
`SegmentOptions`, `OcrConfig`, `OcrClassifierConfig`, `OcrInput`,
`EmbedderConfig`, `EmbeddingOutputConfig`, `FaceRecognizerConfig`,
`SessionConfig`, `EpPreference`, `ProviderOption`, `NormalizeConfig`,
`CropBox`, `DocumentMaskConfig` are declared in the spec file referenced above.
Field-level defaults are documented inline there; the stable ones are:

- Detector input defaults: `rgb888`, `fit` (letterbox), pad value `114`.
- Embedding/face models resize (`stretch`) rather than letterbox.
- OCR recognition defaults: RGB, 48 px height, `x/255`, mean/std `0.5`; CTC
  blank index `0`.
- `provider` is a shorthand for a single entry in `session.executionProviders`;
  an explicit `executionProviders` list wins.

## Errors

Rejections surface as a `VisionError` carrying a stable `code`:

```ts
import { VisionError } from "@react-native-nitro-onnx/vision";

try {
  await detector.loadFromFile(modelPath, { type: "yolo" });
} catch (error) {
  if (error instanceof VisionError && error.code === "invalid_argument") {
    // caller-side config problem
  }
}
```

| `code` | Meaning |
| --- | --- |
| `invalid_argument` | Inconsistent buffer, view or option; model/input name missing or out of range |
| `unsupported_format` | Pixel format or container this build does not handle |
| `unsupported_operation` | Valid request outside the current contract; provider unavailable or cannot initialize |
| `decode_failed` | Container parsed but pixel data could not be produced |
| `out_of_memory` | Allocation size overflow or actual allocation failure |
| `internal` | Invariant broken; a bug in the package |
| `timeout` | A pipeline stage function did not answer within its `timeoutMs` deadline |
| `cancelled` | The frame was withdrawn before the stage finished (`stop()` / `release()`) |

`error.message` says why. A rejection that does not carry a coded prefix remains a
plain `Error`.

This normalization applies to **asynchronous rejections** only (load and inference
calls that return a `Promise`). Synchronous native calls — geometry factories
such as `createQuad` / `createQuadFromBox`, and sync property accessors — throw
on the JS thread and are **not** converted to `VisionError`; treat those as a
plain `Error` with the native message.

## Sync / async boundary

- Load and inference entries return `Promise`; the native inference runs off the
  JS thread.
- `state`, `labels`, `charset`, `classifierLabels`, `dimensions`, `version` and
  all geometry accessors are synchronous and read the current snapshot.
- One session runs at most one inference in flight; concurrent callers queue on
  that session. Parallel throughput comes from multiple sessions or batch, not
  overlapping `run()` calls.
