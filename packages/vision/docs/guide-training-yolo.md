# Training a Custom YOLO Detector

The package bundles **no weights**. Train a detector outside the app, export it to
ONNX, then load the `.onnx` on device. This guide covers the YOLOv8 / YOLO11
anchor-head layout the detector decodes; dataset format and hyperparameters
follow the Ultralytics upstream.

## Official upstream

These are the authoritative references for training and export:

- [Train Mode – Ultralytics YOLO](https://docs.ultralytics.com/modes/train/) —
  dataset YAML, training loop, hyperparameters.
- [Export Mode – Ultralytics YOLO](https://docs.ultralytics.com/modes/export/) —
  ONNX export options (`opset`, `simplify`, `dynamic`, `imgsz`).
- Model docs: [YOLO11](https://docs.ultralytics.com/models/yolo11/) ·
  [YOLOv8](https://docs.ultralytics.com/models/yolov8/)

## Dataset

Use the standard YOLO detection format:

- `images/` holds training/validation images; `labels/` holds one `.txt` per
  image, each row `class cx cy w h` in normalized coordinates.
- A `dataset.yaml` declares `path`, `train`, `val`, and `names`.
- The order of class names in `names` must match the `labels` array you pass to
  `loadFromFile` at runtime; the decoder indexes boxes by that order.

## Train

CLI:

```bash
yolo train model=yolo11n.pt data=dataset.yaml epochs=100 imgsz=640
```

Or Python:

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # or yolov8n.pt
model.train(data="dataset.yaml", epochs=100, imgsz=640)
```

The trained checkpoint is `weights/best.pt` under the run directory.

## Export to ONNX

```bash
yolo export model=weights/best.pt format=onnx imgsz=640 simplify=True
```

- Leave `opset` at the upstream default unless your ONNX Runtime build needs a
  specific version.
- `dynamic` is optional; see the layout notes below for which axes are actually
  accepted.
- An end-to-end graph already emitting `[1, N, 6]` rows (YOLOv10-style) needs
  `endToEnd: true`; a YOLOv8/v11 anchor/prediction head leaves that flag off.
- Int8-quantized exports work, but verify accuracy and behavior on the target
  device before shipping.

## Verified output layouts & head compatibility

The decoder validates the output tensor before reading it. Only the following
two detection layouts were exercised against real exports; other Ultralytics
variants should be checked on device before shipping.

### Raw anchor / prediction head (YOLOv8 / YOLO11 detection)

- Shape: rank 3, batch 1, `[1, 4+C, A]` (channel-first) or `[1, A, 4+C]`
  (channel-last), where `C` is the number of classes and `A` the anchor count.
- Channels 0–3 are `cx, cy, w, h` (centered, in the letterboxed model space);
  channels `4 … 4+C−1` are the per-class scores. The decoder picks the smaller
  axis as the channel axis, applies score threshold, then runs its own NMS
  (`iouThreshold`).
- Verified real export: YOLO11n, `[1, 84, 8400]` (80 classes).

### End-to-end NMS-free head (YOLOv10-style)

- Shape: `[1, N, 6]` = `x0, y0, x1, y1, score, classId`. Rows are already final
  detections; the decoder does not re-suppress them. Set `endToEnd: true` on the
  detect options.
- Verified real export: YOLOv10n, `[1, 300, 6]`.

### Dynamic dimensions that are accepted

- The anchor count `A` and the class axis `C` are read from the runtime shape,
  so a fixed-size or a dynamic-image-size graph both decode.
- **Batch is fixed to 1.** An output with batch greater than 1 is rejected; do
  not rely on a dynamic batch dimension for the detector.
- The output tensor must be **Float32**. A quantized output encoded as int8/uint8
  is rejected at decode (a quantized model whose ORT session still returns fp32
  logits is fine).

### Heads the detector does not decode

- **Segmentation heads** (YOLOv8/v11-seg mask coefficients plus prototype
  output): use the `Segmenter`, not the detector.
- **Pose/keypoint heads** (YOLOv8/v11-pose) and **OBB rotated-box heads**:
  different output schema; the detector reads neither keypoints nor rotated
  boxes.
- **Objectness-channel heads** (YOLOv5/v7-style `5 + C` with an explicit
  objectness score): the raw decode assumes `4 + C` with no objectness channel;
  that extra channel shifts the class scores and the head misdecodes.
- A raw head whose anchor and channel axes are equal in size, or where anchors
  are fewer than channels (e.g. a very small input where the two axes cannot be
  told apart), is refused rather than guessed at.
- Rank other than 3, batch other than 1, or a non-Float32 output dtype.

## Package contract checklist

Before loading, confirm against [guide-models.md](./guide-models.md):

- **Input** matches what the head was trained with: YOLO exports default to
  `rgb888`, letterbox (`fit`) resize, pad value 114, `1/255` scale. Channel
  order, mean and std are the most common source of low scores rather than
  crashes.
- **Labels** are supplied in model output order via the `labels` array.
- Keep the model license in mind: verify it allows redistribution before
  bundling the `.onnx` or downloading it at runtime.

## Next

- [1. YOLO Object Detection](./examples/01-yolo-detection.md) — load the export
  and read boxes back in source pixels.
- [Models & I/O config](./guide-models.md) — input/output fields and validation.
