# Pixel Formats and NativeImage Usage

## Supported formats

| `PixelFormat` | Channels | Planes | Notes |
| --- | --- | --- | --- |
| `gray8` | 1 | 1 | grayscale |
| `rgb888` | 3 | 1 | R-G-B interleaved |
| `bgr888` | 3 | 1 | B-G-R interleaved |
| `rgba8888` | 4 | 1 | R-G-B-A |
| `bgra8888` | 4 | 1 | B-G-R-A |
| `i420` | Y/U/V | 3 | source-only YUV |
| `nv12` | Y + interleaved UV | 2 | source-only YUV |
| `nv21` | Y + interleaved VU | 2 | source-only YUV |

YUV formats are source-only: a decoded/rectified result returns an interleaved
8-bit format; you cannot request a YUV output.

## The `Image` (NativeImage) handle

`decodeFromFile` / `decodeFromBytes` / `rectifyDocument` return an `Image` that
**owns** its pixel planes natively. Passing the handle around costs nothing; the
pixel buffer does not cross to JS until you copy it.

```ts
const image = await vision.decodeFromFile(path);
image.width;
image.height;
image.format;
image.planeCount;

// Explicit tight-packed copy in the image's own format.
const pixels = image.toArrayBuffer();
```

- `toArrayBuffer()` copies; do not call it on a hot frame path just to hand the
  frame back to another vision method — pass the `Image` directly.
- An `Image` decoded here must stay inside the vision surface. Do not hand it to
  another package's native boundary; foreign hybrid objects are rejected.
- Reuse one decoded `Image` across detector, segmenter and recognizer to avoid
  decoding the same frame twice.

## Decode options

`decodeFromBytes` accepts an optional options object; the file decoder uses the
same defaults.

```ts
const image = await vision.decodeFromBytes(bytes, {
  targetFormat: "rgba8888", // default rgba8888
  orientation: "apply",     // honour EXIF; "ignore" keeps stored orientation
  scaleDenomHint: 1,        // JPEG only: 1 / 2 / 4 / 8
});
```

- `orientation: "apply"` honours EXIF and returns the rotated extent; `"ignore"`
  returns the stored layout.
- `scaleDenomHint` has no platform-decoder equivalent; values other than 1 are
  rejected rather than silently ignored.

## YUV sources

Camera frames commonly arrive as NV12/NV21/I420. Because camera metadata is often
lost, a YUV source requires an explicit color space in the preprocessing config:

```ts
input: {
  width,
  height,
  format: "nv21",
  colorMatrix: { space: "bt709", range: "full" },
}
```

Guessing the matrix surfaces as a colour shift, not an error — set `space` and
`range` from the camera/source metadata.

A frame from `@react-native-nitro-onnx/vision-camera` carries its own matrix:
the capture adapter declares it per frame (`bt601`/`limited` for CameraX's 8-bit
`YUV_420_888`, and on iOS it is read from the buffer's
`kCVImageBufferYCbCrMatrix` attachment plus the `420v`/`420f` range), and every
stage receives it as `colorMatrix` alongside `frameRotation`. A camera pipeline
therefore needs no colour key at all:

```ts
[
  { stageHandle: detector.stageHandle, context: { outputs: ["detections"] } },
  { stageHandle: ocr.stageHandle, context: { outputs: ["detections", "text"] } },
]
```

A matrix named in a pipeline entry still wins over the frame's, which is what a
host that mixes sources wants. A YUV buffer handed to `detectImage` or a stage
directly has no producer to declare for it, so it needs one passed explicitly
(`input.colorMatrix` for a detector, `colorMatrix` in the stage context); without
it the call fails with `invalid_argument` rather than guessing.

The stage converts a subsampled frame to RGB888 once per call, then warps the
crops from that packed copy.

A camera also publishes `frameRotation` (clockwise degrees to upright, `0`, `90`,
`180` or `270`) into every stage's context, per frame. A text line that runs
vertically in a turned buffer — the normal case for a portrait phone — is read
along its long axis, and the rotation says which end of that axis comes first.
Without the key the stage assumes a 90°-turned buffer, which is what
`vision-camera` produces on Android; a host that hands over upright frames
should send `0`.

## Copy and ownership rules

- Views borrow memory; buffers own it. Native code never returns a view into a
  temporary.
- Result buffers outlive the call that produced them; keep the returned struct
  referenced if you retain its `ArrayBuffer`.
- Inference scratch is owned by the session and released on `unload()`.
