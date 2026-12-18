# @react-native-nitro-onnx/vision

The image layer that feeds ONNX Runtime sessions. It owns pixel formats, buffers,
views, geometry and preprocessing, and it does not depend on ONNX Runtime: the
integration layer bridges a `TensorBuffer` to `core::Tensor::fromData` at the
call site.

Two faces, one implementation: a Nitro binding (`Image`, `ImagePipeline`,
`ImageCodec`, `NitroOnnxVision`) for JavaScript, and an opaque native API
(`NativeImage` / `NativePipeline`) for a package that orchestrates preprocessing
without a JS round trip.

## Documentation

Docs are kept in the repository and are not shipped in the npm tarball:

- [API reference](https://github.com/zydbkqf/react-native-nitro-onnx/blob/main/packages/vision/docs/API.md)
- [Compatibility policy](https://github.com/zydbkqf/react-native-nitro-onnx/blob/main/packages/vision/docs/API_COMPATIBILITY.md)
- [Architecture](https://github.com/zydbkqf/react-native-nitro-onnx/blob/main/packages/vision/docs/ARCHITECTURE.md)
- [Examples](https://github.com/zydbkqf/react-native-nitro-onnx/blob/main/packages/vision/docs/examples/README.md)
- [Install & platform guide](https://github.com/zydbkqf/react-native-nitro-onnx/blob/main/packages/vision/docs/guide-installation.md)
- [Models & I/O config](https://github.com/zydbkqf/react-native-nitro-onnx/blob/main/packages/vision/docs/guide-models.md)
- [Train a custom YOLO detector](https://github.com/zydbkqf/react-native-nitro-onnx/blob/main/packages/vision/docs/guide-training-yolo.md)
- [Pixel formats & NativeImage](https://github.com/zydbkqf/react-native-nitro-onnx/blob/main/packages/vision/docs/guide-pixel-format.md)
- [Troubleshooting](https://github.com/zydbkqf/react-native-nitro-onnx/blob/main/packages/vision/docs/guide-troubleshooting.md)

## Supported formats and types

| Area | Surface |
| --- | --- |
| `PixelFormat` / `PixelFormatInfo` | Gray8, RGB888, BGR888, RGBA8888, BGRA8888, I420, NV12, NV21 |
| `ImageView` / `MutableImageView` | Fixed-size borrowed views with per-plane stride, trivially copyable |
| `ImageBuffer` | Owns memory; `alloc` with aligned row strides, `adopt` for zero-copy platform buffers |
| `ImageGeometry` | 2x3 scale+translation, source is always the image handed to `apply()` |
| `PreprocessPlan` | Crop / Resize (Stretch, Fit, Fill) / Normalize / layout, single public entry |
| `TensorBuffer` | Contiguous aligned Float32 storage, bridged by the caller |
| Decoders | JPEG, PNG, WebP, HEIC through the platform decoder (ImageIO / BitmapFactory); vendored JP/PNG/WebP as the fallback |
| Not supported | GPU preprocessing, video, enhancement, rotation/shear/perspective, Lanczos, Area upscale, batch > 1 |

## Contracts

**Dependency boundary.** Vision links `nitro_onnx_core_common` only — the ORT-free
half of core, published as its own pod / SwiftPM product — and must not include
`thirdparty/onnxruntime/include`, `core/tensor.hpp`, `core/session.hpp` or
`core/environment.hpp`. The CMake target fails the configure step if ONNX Runtime
leaks into its link or include interface. Errors are `vision::Error`, not
`core::Error`.

**The platform decoder honours the decode contract.** `decodePlatform()`
returns straight RGBA8888 from ImageIO/BitmapFactory, then converts once to the
requested single-plane 8-bit `targetFormat`; `Orientation::Ignore` returns the
stored layout instead of the rotated extent. `scaleDenomHint` has no platform
equivalent, so values other than 1 are rejected instead of silently ignored.
The Detector asks for RGBA to skip the conversion pass; preprocessing accepts
either layout.

**Views borrow, buffers own.** `ImageView` never owns memory. Nothing returns a
view into a temporary. `TensorBuffer` handed to `core::Tensor::fromData` must
outlive `Session::run()`.

**Geometry describes what executed.** Matrix coefficients come from the realised
output extents, never from the requested scale. A plan's crop is folded into the
matrix, so detection boxes map back to the original image.

**Threading.** A compiled `PreprocessPlan` is immutable and safe to use from
several threads, each with its own destination buffer. Frame pacing (debounce,
throttle, drop-frame) belongs to the caller, not to the plan.

**Alpha order.** With `AlphaAssociation::Premultiplied` and `AlphaMode::Drop`
the resample happens in premultiplied space, then unpremultiply, then the alpha
plane is dropped, because unpremultiplying first would drag semi-transparent
edges towards black. A straight-alpha source keeps its edge leakage: that is a
documented limitation, not a stride or interpolation bug.

**YUV.** The colour matrix must be supplied explicitly (`ColorMatrix` has no default: camera metadata is often missing and a wrong guess shows as a colour shift, not an error). On the 8-bit path (`apply()`) I420 / NV12 / NV21 convert to RGB at full resolution before any resize, because resampling three planes with different extents would fold chroma subsampling into the interpolation weights; chroma is upsampled nearest-neighbour. `applyToTensor()` does not: the fused kernel samples luma and chroma at their own coordinates for each output pixel, with chroma left-aligned horizontally and sited half a chroma row lower, so no full-resolution RGB intermediate exists and Area interpolation over subsampled data stays on the two-stage path.

**HEIC.** `identify()` recognises the ISO-BMFF brands; `decode()` does not implement it and throws `UnsupportedOperation` pointing at the platform decoder. The detector path always tries the platform decoder first for every format, HEIC included, so all formats share one pixel pipeline; the vendored codecs are only the fallback when no platform decoder exists (the host test suite). On Android the platform decoder is a small Kotlin `BitmapFactory` bridge resolved during `JNI_OnLoad`, because `AImageDecoder` is not exported to the app linker namespace on every ROM. `BitmapFactory` covers JPEG/PNG/WebP on every supported `minSdk`, and HEIC on API 28+. EXIF orientation comes from AndroidX `ExifInterface` because the platform one only reads JPEG/RAW and silently ignores PNG eXIf; the transform is applied in C++ after straight-alpha decode, so a rotated image does not allocate a second bitmap. on older devices HEIC still fails because there is no vendored implementation. Its class and JNI entry points are kept from R8 by `android/consumer-rules.pro`; decoded RGBA is written straight into the native `ImageBuffer` (with a tight scratch only when the 64-byte row alignment needs padding).

**`apply()` vs `applyToTensor()`.** `apply(src, dst)` writes an 8-bit
`ImageBuffer`; `applyToTensor(src, dst)` writes Float32 in the model's layout and
normalisation. They share one plan and one geometry, but not one code path:

- `applyToTensor()` runs a single fused kernel from source pixels to Float32 —
  sample, channel map, mean/std, layout — for the common cases: up to four
  channels, no alpha premultiply/unpremultiply, no grey output, and no Area
  interpolation over a subsampled source. The kernel is the same scalar one the
  reference tests pin down (`-ffp-contract=off` oracle, `1e-5` tolerance), and it
  is parallelised with `core::parallelFor`.
- Everything else falls back to materialising an 8-bit image with `apply()` and
  converting it in a second pass: grey output, premultiplied + drop, alpha→grey,
  Area over I420/NV12/NV21.

**Allocations.** Neither entry point allocates its destination; the caller
reuses it. The fused path allocates nothing per frame. The two-stage path
allocates one 8-bit scratch image, which is where a per-thread pool would help
next.

## JS API

```ts
const vision = getOnnxVision();
const detector = vision.createDetector();

await detector.loadFromFile(modelPath, {
  type: "yolo", // required: yolo | paddle-db | document-quad | document-mask | blazeface | movenet
  labels: ["person", "bicycle", /* ... */],
  input: { width: 640, height: 640 }, // only needed for static-shape overrides
  scoreThreshold: 0.25,
  provider: "coreml", // optional shorthand; vision EPs are not device-verified in this release — benchmark on the target device
});

const detections = await detector.detectFromFile(imagePath);
for (const d of detections) {
  console.log(d.label, d.score, d.x0, d.y0, d.x1, d.y1, d.quad);
}
```

`provider` is the one-line form: it inserts a single optional execution
provider before CPU. Use `session.executionProviders` instead when the provider
needs options (`{ name: "qnn", options: [{ key: "backend_path", value: "libQnnHtp.so" }] }`)
or when a fallback order is needed; an explicit list wins over `provider`.

`classes` keeps only the class ids you name, and is the cheapest way to stop a
crowded scene — a parking lot, a shelf — from filling the result list with boxes
for objects nobody asked about:

```ts
await detector.loadFromFile(modelPath, { type: "yolo", classes: [0, 2] });
const cars = await detector.detectFromFile(imagePath); // person + car only
const people = await detector.detectFromFile(imagePath, { classes: [0] });
```

Ids index `labels`, so the meaning is whatever the model's label list says. Omitted
or empty accepts every class; a per-call `classes` replaces the load default
outright, so `{ classes: [] }` clears it. The filter is a whitelist applied inside
the decoder, not to its output, and it never re-labels a box: the raw YOLO head
still takes the model's own highest-scoring class for each anchor and only then
asks whether that class was requested, so an anchor whose best class is 0 comes
back as nothing when you ask for `[5]` rather than as a weak class-5 box. The
survivors go through NMS and `maxDetections` together, so a rare requested class
is not squeezed out by 300 high-scoring boxes of a class you did not ask for. `maxDetections` therefore counts the boxes you
actually receive. On an end-to-end `[1, N, 6]` head the rows are filtered before
the cap; there the model's own NMS ran first, so a class the model dropped is not
recoverable. Families with no class notion (Paddle DB, document, face, pose) are
filtered after decoding, which for them changes nothing. The camera pipeline
stage built from this detector uses the load-time `classes`, because a stage has
no per-frame options.

On Android, optional EPs (QNN, NNAPI, XNNPACK) are opt-in; CPU is the
default guaranteed route. A session that falls back to CPU still reports
success, so confirm on the target device that the chosen EP actually partitions
operators and keeps accuracy before relying on it.

**The QNN EP (`provider: "qnn"` / `executionProviders` with a QNN entry) may
crash the app.** Vision graphs that carry dynamic shapes (`Shape`, `Gather`,
`Slice`, `Reshape`, `Where`) or quantized ops (`MatMulInteger`, `ConvInteger`,
`DynamicQuantizeLinear`) are largely rejected by the HTP backend and fall back to
CPU; a small sub-graph that does reach the HTP can still fail at graph
prepare/execute, and a backend heap corruption can kill the process
(SIGABRT/SIGSEGV). Native fatal errors like these are **not** caught and
converted to JS errors. Before shipping any non-CPU EP, run the real model on the
target device with real frames, warm up once, and verify the session creates,
outputs are accurate, and the app survives repeated load/infer/unload. Otherwise
stay on CPU.

A `quad` that comes back from a detector or OCR is a native `Quad`, not a
plain object. Build one with either factory and convert it to a box in the
origin you need:

```ts
const quad = vision.createQuad([{ x: 10, y: 20 }, { x: 110, y: 20 },
                                { x: 110, y: 70 }, { x: 10, y: 70 }]);
quad.toBox();          // { x: 10, y: 20, width: 100, height: 50 }
quad.toBox("center");  // { x: 60, y: 45, width: 100, height: 50 }

vision.createQuadFromBox({ x: 10, y: 20, width: 100, height: 50 });
vision.createQuadFromBox({ x: 60, y: 45, width: 100, height: 50 }, "center");
```

`createQuad` requires exactly four finite points with non-zero area; corners
are stored in the caller's order. `createQuadFromBox` applies the same area
check after the float cast, so a box whose corners collapse at large
coordinates or whose positive width underflows to zero is rejected rather
than producing a degenerate quad. `toBox` takes the axis-aligned bounds, so a
perspective quad still produces the correct enclosing box.

Loads are generation-guarded. Every `load*` call and every `unload()` bumps a
generation counter, and a worker only commits if its generation is still current.
Consequently, two overlapping loads cannot let the older one overwrite the newer
one, and a load that is still parsing when `unload()` runs rejects with
`load superseded by a newer request` instead of resurrecting the object. A failed
reload keeps the previously serving model.

`createDetector()` and `createOcr()` are the factories; each object owns its
ORT session, preprocessing plan and labels/charset. `decodeFromFile` /
`decodeFromBytes` return an `Image` handle whose pixels stay native, so a
detector and a recognizer can share one decode:

```ts
const image = await vision.decodeFromFile(imagePath);
const detections = await detector.detectImage(image);

const ocr = vision.createOcr();
await ocr.loadFromFile(recModelPath, { charset: ["a", "b", "c", /* ... */] });
const lines = await ocr.recognizeImage(image, [{ x0, y0, x1, y1, quad }]);

// Optional PaddleOCR 0/180 classifier; the second label means "rotate 180°".
await ocr.loadClassifierFromFile(clsModelPath);
```

`DetectorConfig.type` is required. `"yolo"` decodes a YOLO detection tensor;
`"paddle-db"` decodes a PaddleOCR DB probability map into one detection per
text line, with no class label and a `quad` in top-left → top-right →
bottom-right → bottom-left order. `"paddle-db"` defaults to a 960×960 dynamic
input and Paddle's ImageNet mean/std; a fixed export uses its declared extents.
This is deliberately not auto-detected: a DB map `[1,1,H,W]` and a YOLO tensor
`[1,N,4+C]` can look alike at low N, and wrong decoding fails far from the cause.

YOLO decoding accepts `[1,4+C,N]` and `[1,N,4+C]` tensors without objectness
(YOLOv8/v11) and `[1,N,6]` end-to-end rows when `endToEnd: true` is set
(YOLOv10). YOLOv5/v7 raw outputs put objectness at channel 4 and are not decoded;
their scores would be read as class probabilities. Pass `endToEnd` explicitly
rather than guessing from the tensor shape.

The DB post-processing is a dependency-free approximation, not a line-for-line
port of PaddleOCR's `DBPostProcess`: it thresholds connected components, takes a
convex hull and minimum-area rectangle, unclips that rectangle, and uses the
same threshold for pixel and box scores. Paddle's contour offsetting and
separate box-score cutoff can differ on noisy backgrounds. The path has been
validated against the real PP-OCRv5 `det`/`cls`/`rec` ONNX exports (including
upside-down text); synthetic rectangles remain the unit-level regression only.

`document-quad` reads a direct four-corner regression (`[8]`, `[1,8]`,
`[4,2]`, `[1,4,2]` or `[1,1,4,2]`). Corners are normalized to the model input
by default and stretched back to the source frame; `coordinates: "pixels"` switches
the output contract to input pixels. `document-mask` thresholds a foreground
map (`[H,W]`, `[1,H,W]`, `[1,1,H,W]` or `[1,C,H,W]`, channel 0) and extracts
four extremes (`min(x+y)`, `max(x+y)`, `max(x-y)`, `min(x-y)`). Both return one
detection and keep a perspective `quad`; they do not reduce the page to an axis-
aligned rectangle. Document types default to 512×512 and stretch (not letterbox
or centre-crop) so normalized corners stay source-relative; pass
`input.resizeMode` when a model was trained on padded frames.

DocTR / DB detection exports emit raw logits, not probabilities. The decoder
defaults to `documentMask: { activation: "auto", region: "all" }`: sigmoid is
applied when values leave 0..1, and all foreground regions are merged. That
makes a real DB export work without an external Sigmoid node, but DB detects
text regions, so the resulting quad is the page's **content bounds**, not the
physical paper edge. Use `region: "largest"` for a page-shaped mask and
`activation: "none"` for a model that already ends in sigmoid.

```ts
await detector.loadFromFile(dbPath, {
  type: "document-mask",
  input: {
    width: 1024,
    height: 1024,
    resizeMode: "stretch",
    normalize: {
      meanNormalized: [0.798, 0.785, 0.772],
      stdNormalized: [0.264, 0.2749, 0.287],
    },
  },
  documentMask: { threshold: 0.5, activation: "auto", region: "all" },
});
```

```ts
const doc = await vision.rectifyDocument(image, detection.quad!, {
  width: 1240, // optional; defaults to the quad's longer horizontal edge
  height: 1754,
});
```

`rectifyDocument` accepts a single-plane RGB888, RGBA8888 or Gray8 image and
returns RGB888. Width and height must be positive finite integers; YUV input is
rejected rather than guessed. The sampler reuses the same homography and
bilinear kernel as the OCR quad crop.

`blazeface` decodes MediaPipe short-range 896 anchors from
`regressors [1,896,16]` and `classificators [1,896,1]`, returning six
landmarks (eyes, nose, mouth, ears). `blazeface: { activation }` interprets the
classificator score: `"sigmoid"` (default) applies sigmoid to the MediaPipe
short-range logit export; `"identity"` when the head already emits probabilities;
`"auto"` keeps the legacy max>1 heuristic for unknown exports. `movenet` decodes `[1,1,17,3]` or
`[1,17,3]` as `(y,x,score)`, returns at most one person and names the 17 COCO
joints; its default input is 192×192, centre-cropped (`fill`), with raw 0–255 pixels.
`detectImage` accepts models whose image input is Float32, Uint8 or Int32: the
fused preprocess still writes Float32, then the tensor is rounded and clamped
(0–255 for Uint8, int32 range for Int32) before `session.run`. The original INT32
MoveNet export therefore loads directly; no Cast wrapper is needed.

`Segmenter` is the instance-segmentation counterpart to `Detector`. It decodes a
YOLOv8/v11-seg prediction head (`[1,4+C+32,N]` or its transpose) plus a
prototype head (`[1,32,H,W]` or `[1,H,W,32]`), does per-class NMS and returns
`Segmentation[]` with `classId`, `score`, `xyxy` and a bbox-local uint8 mask
(255 inside, 0 outside). The mask origin is the box top-left; `maskWidth` and
`maskHeight` are the sampled extent, capped by `maxMaskExtent` (512 by default),
so scale mask pixels by `box.width / maskWidth` when overlaying. Labels are optional
metadata; class ids stay the model's raw ids.

```ts
const segmenter = vision.createSegmenter();
await segmenter.loadFromFile(segModelPath); // first output = predictions, second = prototypes
const instances = await segmenter.segmentImage(image);
for (const s of instances) {
  const mask = new Uint8Array(s.mask);
  // mask is s.maskWidth * s.maskHeight bytes, local to (s.x0, s.y0)
}
```

Real-model coverage: BlazeFace (MediaPipe short-range), the original INT32
MoveNet Lightning export, YOLOv8n-seg and DocTR / DB (`db_mobilenet_v3_large`,
1024×1024, raw logits) were exercised end to end on Android and iOS. YOLO11n-seg
was not validated: the downloaded export was a truncated protobuf. The
document-quad path still relies on a synthetic contract; `document-mask` has
both synthetic coverage and the real DocTR / DB model above. The exact model
files, hashes, preprocessing settings and recorded platform results live in
[REAL_MODELS.md](./REAL_MODELS.md).

`ImageEmbedder` is the generic image-to-vector layer: any single-input ONNX
model whose output is a flat `[1, D]` tensor, an NCHW/NHWC map, or a token
sequence. Preprocessing reuses `DetectorInput`, so extent, resize mode and
normalisation are configured once; the output side takes `outputName`,
`pooling` (`"none"`, `"mean"` for spatial or token average, `"cls"` for token 0),
`layout` for 4-D mean pooling and an optional `dimensions` for dynamic shapes.
Input must be a Float32 image tensor: the fused preprocess writes Float32 and
there is no Uint8/Int32 conversion pass yet. A 1-, 3- or 4-channel model selects
Gray8, RGB888 or RGBA8888 automatically; an explicit `input.format` with a
different channel count is rejected at load instead of failing on the first
frame. Export is Float32 and L2-normalised by default. Batch is supported only
when the model declares a dynamic batch dimension; `embed()` keeps the
single-image path for fixed batch-1 and fixed batch-N models, while
`embedImages()` rejects them, including a one-element list, instead of padding
and dropping results. Non-float32 output, NaN/Inf and a zero
norm are rejected. Cosine similarity, thresholds and any gallery stay in
JavaScript; this layer returns vectors only.

```ts
const embedder = vision.createImageEmbedder();
await embedder.loadFromFile(modelPath, {
  output: { pooling: 'mean', layout: 'nchw' },
  maxBatchSize: 8, // optional; one model run, default 8
});
const vector = await embedder.embedFromFile(imagePath); // { dimensions, data: Float32Array }
const vectors = await embedder.embedImages([imageA, imageB]); // dynamic-batch models only
```

`FaceRecognizer` builds on the same engine. Give each face five landmarks (left
eye, right eye, nose, left mouth corner, right mouth corner) and the source is
similarity-aligned to the ArcFace template at the model's input extent before
the embedding runs. With only a box, five points are derived from fixed
proportions inside the box; that removes the aspect mismatch but cannot undo
in-plane rotation the way landmarks do. The default face normalisation is
`x/255`, mean/std `0.5`; override it through `input.normalize` for a model with a
different convention.

```ts
const recognizer = vision.createFaceRecognizer();
await recognizer.loadFromFile(arcFacePath);
const [vector] = await recognizer.recognizeImage(image, [{ landmarks: fivePoints }]);
```

Real-model coverage: InsightFace MobileFaceNet (`w600k_mbf`, 112×112 in, 512-d
out) was exercised through the embedding engine and as a face recogniser on
both platforms: a near-duplicate pair scored 0.987–0.992 versus 0.102–0.110 for
a different identity, and aligned recognition scored 0.982–0.992 versus
0.251–0.290. Those pairs are the same photo with a brightness change, not two
captures across pose, lighting or device, so they prove the pipeline and the
ranking, not real-world recognition accuracy. The box-fallback scores
(0.635/0.646) compare a box embedding with the landmark-aligned embedding of the
same image; they are a consistency check, not an accuracy figure or a threshold.

That weight is normally released for non-commercial research; it is not shipped
and the caller supplies a model with a suitable licence.

`Ocr` is recognition-only: it consumes caller-supplied boxes and never guesses
whether a model has a text-detection head. A `TextRegion` may carry a `quad`;
when present, recognition warps that quad instead of the axis-aligned box, so a
rotated line does not carry its background into the recogniser. The optional
classifier runs first on the same quad and rotates the crop 180° when its second
class wins; the chosen rotation is returned on `TextLine.rotation`.

The PaddleOCR rec input defaults to RGB, 48-pixel height, x/255 and mean/std
0.5; `charset` excludes the CTC blank and `blankIndex` defaults to 0. PP-OCRv5's
dictionary needs the ASCII space appended before the blank class. PP-OCRv4 and
RapidOCR's mobile pack use the same path with a smaller dictionary: PP-OCRv4's
`ppocr_keys_v1` has 6623 entries, so its charset is 6624 after the appended
space. A dynamic-width
model gets a width derived from each crop's aspect ratio, rounded up with
PaddleOCR's 320-pixel minimum and capped at 4096 pixels by default
(`input.maxWidth`, minimum 320, raises the cap). This cap only applies to dynamic
widths: a fixed-width export, even one wider than 4096, loads as declared. The
input batch must be 1; a fixed batch of 2 is rejected at load rather than at the
first crop.

Bytes that originate in JS are copied on the JS thread before the worker
decodes them; a path is read on the worker. The detector plan is compiled lazily
from the first frame and recompiled when the source extent or format changes.
OCR samples its quad straight into the Float32 tensor with one projective
mapping, so the crop is never materialised as an intermediate image.

## iOS packaging

CocoaPods: `NitroOnnxVision.podspec`. Swift Package Manager: `Package.swift`.
Both compile the same C++ sources; the autolinking file nitrogen generated adds
the spec sources and the pod dependency on `NitroModules`.

The pod is named after `nitro.json`'s `iosModuleName`, not after the repo's
`RNNitroOnnx*` family: generated headers are included as
`<NitroOnnxVision/HybridImageSpec.hpp>` by the packages that compose this one,
and CocoaPods exposes public headers under the pod's own name. SwiftPM gets the
same two prefixes from `nitrogen/spm/include`, a directory of committed links to
`include/` and `nitrogen/generated/shared/c++/`.

**In-process decoding is not part of the iOS targets.** The vendored JPEG/PNG/WebP
codecs in `thirdparty/` are built by CMake because their headers (`jconfig.h`,
`pnglibconf.h`) are generated at configure time; a podspec cannot express that
without a prebuild step, so those platforms get pixels straight from ImageIO /
`CVPixelBuffer` through `createImage`. Desktop and the test suite keep the codecs. `Decoder.cpp` is still
compiled on iOS so `vision::decode` exists for `CodecObject`; without the codec
macros it reports the format as unsupported.

**The production source set is explicit.** Both manifests mirror `VISION_SOURCES`
in `CMakeLists.txt` instead of globbing `cpp/`: `cpp/bench` has its own `main()`
and `cpp/internal/scalar_reference.cpp` is the correctness oracle, which must be
linked only into the reference tests. A `cpp/internal/*.cpp` glob silently pulled
both into a shipping build.

## Models and licenses

This package ships **no models or weights** — no `.onnx` files, quantized fragments or test
checkpoints. `Detector`, `Ocr`, `Segmenter`, `ImageEmbedder` and `FaceRecognizer` only decode images, preprocess pixels, run a
caller-supplied model through ONNX Runtime and map tensors to results, so nothing here is a model
distribution or a derivative work of one.

You obtain the model yourself and remain responsible for its licence: research-only and
non-commercial weights are not made commercial by being loaded here, and the same terms apply to
models downloaded by tests or CI. Model names and links in this README are compatibility
references, not endorsements. Face-related models additionally carry biometric and privacy
obligations that are separate from copyright. ONNX Runtime keeps its Apache-2.0 notice in the root
`NOTICE`.

## Build

```
cmake -S packages/vision -B build-vision -DNITRO_ONNX_VISION_BUILD_TESTS=ON
cmake --build build-vision
ctest --test-dir build-vision
```

No third-party runtime is needed for the decoder-less tests. The decoders add
libjpeg-turbo, libpng and libwebp, with full licence text under
`THIRD_PARTY_LICENSES/` and entries in the root `NOTICE`.
