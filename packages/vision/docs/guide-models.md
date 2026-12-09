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

The two embedding rows carry alignment and preprocessing constraints the table
cannot show; see [Embedding models](#embedding-models-imageembedder-and-facerecognizer).

## Model sources

Prefer the official source; the prebuilt ONNX column lists ready-to-use ONNX
weights (an author release or a community mirror) when one is available.

| Family (`type`) | Official source | Prebuilt ONNX |
| --- | --- | --- |
| `yolo` detector; YOLOv8/v11-seg segmenter | Ultralytics YOLOv8 <https://docs.ultralytics.com/models/yolov8/> · YOLO11 <https://docs.ultralytics.com/models/yolo11/>; weights ship as `.pt`, export ONNX with `yolo export format=onnx` | YOLOv8n-seg: <https://hf-mirror.com/mobilint/YOLOv8n-seg/resolve/main/yolov8n-seg.onnx> |
| `paddle-db` (PP-OCRv5 det), PP-OCRv5 cls/rec | PaddleOCR PP-OCRv5 <https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/algorithm/PP-OCRv5/PP-OCRv5.md> · model list <https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/model_list.md> · convert to ONNX: <https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/inference_deployment/others/obtaining_onnx_models.md> | — |
| RapidOCR PP-OCRv4 mobile pack (det/cls/rec) | RapidAI/RapidOCR <https://github.com/RapidAI/RapidOCR> · ModelScope pack <https://www.modelscope.cn/models/RapidAI/RapidOCR>; same `paddle-db` + CTC decoders as PP-OCRv5 | det: <https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx> · rec: <https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile.onnx> · cls: <https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx> · dict: <https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/paddle/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile/ppocr_keys_v1.txt> |
| `document-quad` | Contract-only synthetic fixture; no public weights. | — |
| `document-mask` (DocTR DB) | DocTR <https://github.com/mindee/doctr>; official weights ship as PyTorch. | DB MobileNetV3-Large: <https://hf-mirror.com/Felix92/onnxtr-db-mobilenet-v3-large/resolve/main/model.onnx> |
| `blazeface` | MediaPipe BlazeFace <https://github.com/google/mediapipe>; official ships TF/TFLite. | Short-range: <https://hf-mirror.com/unity/inference-engine-blaze-face/resolve/main/models/blaze_face_short_range.onnx> |
| `movenet` | MoveNet Lightning, TF Hub <https://tfhub.dev/google/movenet/singlepose/lightning/4> | ONNX mirror: <https://hf-mirror.com/Xenova/movenet-singlepose-lightning/resolve/main/onnx/model.onnx> |
| CTC recognizer (`Ocr`) | PaddleOCR recognition models in the list above; any CTC graph with a matching charset. | — |
| image-to-vector embedder | Bring your own backbone; no fixed vendor source. | — |
| ArcFace backbone (`FaceRecognizer`) | InsightFace <https://github.com/deepinsight/insightface> · ArcFace model zoo <https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch> | — |

- Official weights are often `.pt`, `.tflite`, `.pdmodel` or TF Hub snapshots;
  convert or export to ONNX before loading.
- Prebuilt ONNX entries are third-party HuggingFace conversions mirrored through
  hf-mirror.com. Re-check the license, input shape and output semantics on-device;
  this package does not redistribute them.
- `—` means neither an official ONNX nor a verified community ONNX was listed for
  that family.

## Embedding models: ImageEmbedder and FaceRecognizer

Both objects run the same engine and take the model from the caller, so neither
ships a fixed weight set. What differs is the contract the graph has to satisfy.

`ImageEmbedder` — any image-to-vector backbone (CLIP vision tower, an image
retrieval model, a classifier used as a feature extractor). The engine reads the
input size, layout and channel order from the model, so only the parts the graph
cannot describe need stating: `resizeMode` defaults to `stretch` (embedding
models are trained on whole-image resize, not letterbox), and `output.pooling`
defaults to `none`, i.e. the graph must already emit a flat vector or a tensor
that reduces to one.

`FaceRecognizer` — an ArcFace-style backbone. The library supplies the alignment
and the preprocessing, which pins the model down more than the generic box above
suggests:

- **Alignment**: a 5-point ArcFace template on a 112x112 canvas
  (`FaceAlign.cpp`); the points come from the BlazeFace keypoints, and a
  detection without landmarks falls back to a plain box crop. A model trained on
  a different template or on unaligned crops loads fine and scores poorly.
- **Preprocessing**: `(x / 255 - 0.5) / 0.5` in RGB, `stretch` resize, applied by
  default (`faceNormalize`). Override only if the graph was trained otherwise.
- **Input**: one face per run, NCHW; the extent is read from the model, and 112x112
  is the size the template assumes.
- **Output**: a flat embedding (`pooling` `none`) or a reducible tensor;
  `dimensions` is inferred from the output shape when not given. 512 is typical
  (w600k_r50, mobilefacenet); smaller backbones are fine as long as the vector
  stays consistent between enrolment and verification.
- **Normalisation**: L2 by default, so cosine similarity is a plain dot product.

Int8-quantised exports of these backbones work; they are what was verified on
device.

A bad embedding does not raise an error: it shows up as a cosine of ~0.0 between
two frames of the same face. Check the warp first (landmarks detected, the face
actually inside the box) before suspecting the model.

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
- Embedder/face: `output.pooling` (`none` / `mean` / `cls`, default `none`),
  `output.layout`, `output.dimensions` (inferred when omitted), `output.normalize`
  (default on, see [Embedding models](#embedding-models-imageembedder-and-facerecognizer)).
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
