# Models: Download, License and I/O Configuration

## Model distribution

- The package bundles **no weights**. Bring your own ONNX model and verify its
  license before you ship it in an app or download it at runtime.
- Examples use placeholder paths; do not place research-only or non-redistributable
  weights inside the published package or its sample assets.
- For the set of models already validated end to end, see
  [`REAL_MODELS.md`](../REAL_MODELS.md). Treat that list as development evidence,
  not a release certification; confirm your own model on the target device.

## Where to place a model

- **App bundle (read-only):** include the `.onnx` in the platform asset/bundle and
  resolve its path at startup; load with `loadFromFile`.
- **Documents/cache directory:** download models at runtime (with a manifest and
  checksum) and load from a writable path; `loadFromBytes` accepts a downloaded
  `ArrayBuffer` for in-memory loading.
- Keep model files out of the JS bundle so they are not duplicated per platform
  build.

## Choosing the model family

| Task object | `type` / model family | What the model must emit |
| --- | --- | --- |
| `Detector` | `yolo` | detection head, anchor decoded or end-to-end |
| `Detector` | `paddle-db` | text-line probability map |
| `Detector` | `document-quad` | four normalized corners |
| `Detector` | `document-mask` | DocTR/DB text mask |
| `Detector` | `blazeface` | box + six landmarks |
| `Detector` | `movenet` | 17 COCO joints |
| `Segmenter` | YOLOv8/v11-seg | prediction head + prototype head |
| `Ocr` | CTC recognizer | token logits; charset excludes blank |
| `ImageEmbedder` | image-to-vector | flat vector or reducible tensor |
| `FaceRecognizer` | ArcFace backbone | face embedding vector |

## Input configuration

`input` overrides what the model declares in its metadata; omit fields to inherit
the model's own input shape and layout.

- `width` / `height`: tensor extent.
- `format`: channel order expected by the model; YOLO exports default `rgb888`.
- `layout`: `nchw` / `nhwc`, inferred from the input shape when omitted.
- `resizeMode`: `fit` (letterbox, default for detectors), `stretch` (default for
  embedding/face models), `fill`.
- `normalize`: `scale` (default `1/255`), `meanNormalized`, `stdNormalized`,
  applied after the scale.
- `padValue`: letterbox fill, default 114 (Ultralytics convention).

## Output configuration

- `outputName`: choose a non-first output; empty means the first output.
- Segmenter: `protoOutputName` defaults to the second output.
- Embedder/face: `output.pooling` (`none` / `mean` / `cls`), `output.layout`,
  `output.dimensions`, `output.normalize`.
- OCR: `blankIndex` (default 0), `softmax` when the graph does not bake softmax
  in; `charset` is the dictionary in model order excluding blank.

## Validation you should do once

- Confirm input channel order, mean/std and line height match the model's training
  preprocessing — mismatches are the most common cause of low scores rather than
  crashes.
- Confirm the declared `dimensions` matches the actual vector length; a mismatch is
  rejected after the first run.
- For a dynamic-batch model, `embedImages` / multi-face recognition batch; a fixed
  batch model rejects batched calls.
