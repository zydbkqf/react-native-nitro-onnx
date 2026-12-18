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
- `dynamic` is optional; the package reads both fixed and dynamic batch/shape
  graphs.
- An end-to-end graph already emitting `[1, N, 6]` rows (YOLOv10-style) is
  detected automatically; a YOLOv8/v11 anchor/prediction head is decoded by the
  detector.
- Int8-quantized exports work, but verify accuracy and behavior on the target
  device before shipping.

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
