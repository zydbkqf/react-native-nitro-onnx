# Real-model regression record

Last recorded: 2026-12-03, Android emulator and iOS simulator.

Models and fixtures are **not** committed. Download them into `/tmp/models_v4`
and serve the fixture set on `http://127.0.0.1:9999`; the hashes below identify
the exact files used for this record.

## Coverage matrix

| Model / task | Model input | Decoder config | Android | iOS |
| --- | --- | --- | --- | --- |
| PP-OCRv5 det (DB) | dynamic, 960×960 default | `type: "paddle-db"` | verified | verified |
| PP-OCRv5 cls (0/180°) | 3×48×192 | `loadClassifierFromFile` | verified | verified |
| PP-OCRv5 rec (CTC) | dynamic width, 48 px | `charset = dict + " "` | verified | verified |
| RapidOCR PP-OCRv4 det (DB) | dynamic 960×960 default | `type: "paddle-db"` | verified | verified |
| RapidOCR PP-OCRv4 cls (0/180°) | 3×48×192 | `loadClassifierFromFile` | verified | verified |
| RapidOCR PP-OCRv4 rec (CTC) | dynamic width, 48 px | `charset = ppocr_keys_v1 + " "` (6624) | verified | verified |
| BlazeFace short-range | `[1,128,128,3]` | `type: "blazeface"`, `scoreThreshold: 0.5` | verified | verified |
| MoveNet Lightning, INT32 | `[1,192,192,3]` INT32 | `type: "movenet"`, `scoreThreshold: 0.3` | verified | verified |
| YOLOv8n-seg | dynamic `[1,3,H,W]` | `Segmenter` defaults | verified | verified |
| DocTR / DB `db_mobilenet_v3_large` | `[1,3,1024,1024]`, raw logits | `document-mask`, see below | verified | verified |
| InsightFace `w600k_mbf` | `[1,3,112,112]` float32 | `ImageEmbedder`, vector only | verified | verified |
| InsightFace `w600k_mbf` | `[1,3,112,112]` float32 | `FaceRecognizer`, 5-point or box | verified | verified |
| document-quad | synthetic `[1,3,512,512]` → `[1,4,2]` | `type: "document-quad"` | contract only | contract only |
| YOLO11n-seg | n/a | n/a | **not verified** | **not verified** |

YOLO11n-seg was deliberately left out: the downloaded export was a truncated
3.4 MB protobuf. The README does not claim support for it.

## Preprocessing configs used

### DocTR / DB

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

`db_mobilenet_v3_large` emits `logits [1,1,1024,1024]`. `activation: "auto"`
applies sigmoid because the logits leave 0..1; `region: "all"` merges the text
regions. The quad is the page content bounds, not the paper edge.

### MoveNet, original INT32 export

No Cast wrapper and no input override: the 192×192 `fill` default, scale 1 and
empty mean/std produce raw 0–255 pixels, and the detector converts the Float32
preprocess output to Int32 in place before `session.run`.

### BlazeFace

No input override apart from the 0.5 score threshold. Defaults are 128×128,
`fit`, scale `2/255`, mean `[1,1,1]`, std `[1,1,1]`.

### PP-OCRv5

`det.onnx` uses the Paddle defaults: dynamic 960×960, Paddle ImageNet mean/std.
The recogniser charset is the PP-OCRv5 dictionary plus one ASCII space, with
blank index 0. The classifier is loaded separately and returns the 0/180
rotation.

### RapidOCR PP-OCRv4 mobile pack

Same Paddle preprocessing as the PP-OCRv5 det/rec models. The recogniser
dictionary is `ppocr_keys_v1` (6623 entries); append one ASCII space before the
blank class, giving a 6624-char charset. The v4 pack does not emit an English
word-boundary space the way v5 does, so adjacent Latin tokens can concatenate
in the output.

## Files and hashes

SHA-256 prefixes; full files were used locally.

| File | Size | SHA-256 prefix | Source |
| --- | ---: | --- | --- |
| `blazeface.onnx` | 409 KB | `587fa34c93de9a52` | `https://hf-mirror.com/unity/inference-engine-blaze-face/resolve/main/models/blaze_face_short_range.onnx` |
| `movenet.onnx` | 9.0 MB | `1ad4f8d6c2f776a9` | `https://hf-mirror.com/Xenova/movenet-singlepose-lightning/resolve/main/onnx/model.onnx` |
| `yolov8n-seg2.onnx` | 13 MB | `cb1e689c548b3fa0` | `https://hf-mirror.com/mobilint/YOLOv8n-seg/resolve/main/yolov8n-seg.onnx` |
| `doctr_db.onnx` | 15 MB | `4987e7bdea372559` | `https://hf-mirror.com/Felix92/onnxtr-db-mobilenet-v3-large/resolve/main/model.onnx` |
| `det.onnx` (PP-OCRv5) | 4.6 MB | `4d97c44a20d30a81` | local PP-OCRv5 pack |
| `cls.onnx` | 569 KB | `f4bb53707100c5f3` | local PP-OCRv5 pack |
| `rec.onnx` | 16 MB | `5825fc7ebf84ae7a` | local PP-OCRv5 pack |
| `ch_PP-OCRv4_det_mobile.onnx` | 4.6 MB | `d2a7720d45a54257` | `https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx` |
| `ch_PP-OCRv4_rec_mobile.onnx` | 10.4 MB | `48fc40f24f6d2a20` | `https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile.onnx` |
| `ch_ppocr_mobile_v2.0_cls_mobile.onnx` | 572 KB | `e47acedf663230f8` | `https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx` |
| `ppocr_keys_v1.txt` | 26 KB | `28b2362ad4ab2dc3` | `https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/paddle/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile/ppocr_keys_v1.txt` |
| `face.jpg` | 135 KB | `d185554898c84b9f` | local fixture |
| `bus.jpg` | 810×1080 | `c02019c4979c191e` | local fixture |
| `doc_page.jpg` | 900×1200 | `2757399ba34fc3ec` | synthetic perspective page |
| `ocr_sample.png` | 900×600 | `7fd448d01840b27b` | synthetic three-line OCR page |

`doc_page.jpg` is the shared document fixture for document-quad, document-mask,
DocTR and rectification. The synthetic ONNX files `doc_quad.onnx` and
`doc_mask.onnx` only pin the decoder contract; they are not real-model evidence.

## Recorded results

Android emulator (`nitro-test`, `com.visionconsumer`) and iOS simulator
(`0619B32D-D2C6-4F16-B477-FF37E1DD7195`,
`org.reactjs.native.example.VisionConsumer`), both `RESULT OK`.

- PP-OCRv5: 3 detections and 3 lines, both platforms:
  `"Hello PaddleOCR"` 0.990, `"你好，世界"` 1.000,
  `"Nitro ONNX Vision"` 0.989. The 180° fixture yields 3 lines with
  `rotation: 180` and non-empty text.
- RapidOCR PP-OCRv4 mobile: 3 detections both platforms;
  `v4 ocr ready cls ready chars 6624`; lines `"HelloPaddleOCR"`,
  `"你好，世界"`, `"Nitro ONNX Vision"`. The merged English token reflects the
  v4 dictionary/space handling, not a decode failure.
- BlazeFace: 1 face, 6 landmarks; score 0.505 Android / 0.525 iOS.
- MoveNet INT32: 1 person, 17-joint output; 16 visible joints above 0.2 on
  Android, 17 on iOS; score 0.398 / 0.399.
- Segmenter lifecycle: a load racing an `unload()` rejects with
  `load superseded by a newer request` and leaves the object `idle`; two
  overlapping loads reject the older one and the newer parse failure leaves
  `failed`. Both platforms.
- YOLOv8n-seg: 6 instances; bus `classId 5`, score 0.862, mask 512×508,
  168091 foreground pixels Android / 167932 iOS.
- ImageEmbedder on MobileFaceNet `w600k_mbf`: 112×112 input, 512 dimensions;
  same-identity near-duplicate cosine 0.987 iOS / 0.992 Android, different
  identity 0.110 / 0.102.
- FaceRecognizer on the same model: 512 dimensions, aligned cosine 0.982 for
  the same identity versus 0.290 iOS / 0.251 Android; box fallback returns a
  512-value vector (0.635 iOS / 0.646 Android against its landmark-aligned
  counterpart, a consistency score rather than accuracy). The same-identity
  fixture is a brightness variant of one photo, so cross-pose, cross-lighting
  and cross-device recognition remain unverified.
- DocTR / DB: 1 quad at `111,156 / 568,1045` on the 900×1200 page, both
  platforms.
- document-quad: corners `72,120 / 828,72 / 810,1128 / 90,1080`; rectified
  output `758×1056 RGB888`, top-left sample `249,248,243`.
- document-mask synthetic: corners
  `71.2,120.7 / 828.8,71.5 / 809.5,1128.5 / 90.5,1079.3`.

To reproduce, run the E2E consumer with the files above mounted under its HTTP
fixture server and the model paths matching `App.tsx`.
