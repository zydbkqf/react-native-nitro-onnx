# Examples

Each example walks one task from model load to result. All use the same entry:

```ts
import { getOnnxVision } from "@react-native-nitro-onnx/vision";
const vision = getOnnxVision();
```

| # | Example | Covers |
| --- | --- | --- |
| 1 | [YOLO Object Detection](./01-yolo-detection.md) | Model load, image input, decoded boxes |
| 2 | [Image Segmentation](./02-image-segmentation.md) | Masks, instance boxes, mask coordinate mapping |
| 3 | [PaddleOCR](./03-paddleocr.md) | Detection, direction classifier, recognition flow |
| 4 | [Document Processing](./04-document-processing.md) | Document detection, `Quad`, warp/rectify |
| 5 | [Face Recognition](./05-face-recognition.md) | Five-point alignment, embedding, cosine similarity |
| 6 | [Generic Image Embedding](./06-generic-image-embedding.md) | Custom model, pooling, batched vectors |
| 7 | [MoveNet Pose](./07-movenet-pose.md) | Keypoint detection and result handling |

## Shared conventions

- Model paths and weights are **not** bundled. Place licensed models in the app
  bundle, a documents directory, or download them at runtime; confirm each model's
  license before distribution.
- Load (`loadFromFile` / `loadFromBytes`) and inference run off the JS thread and
  return `Promise`; state and geometry reads are synchronous.
- Reuse one decoded `Image` across detector, segmenter and recognizer to avoid
  duplicate decodes.
- Release a session with `unload()` when the screen closes or the model is swapped.
- Errors surface as `VisionError`; see the [API reference](../API.md#errors).

## Guides

- [Installation and platform configuration](../guide-installation.md)
- [Models: download, license and I/O configuration](../guide-models.md)
- [Train a custom YOLO detector](../guide-training-yolo.md)
- [Pixel formats and NativeImage usage](../guide-pixel-format.md)
- [Troubleshooting and common errors](../guide-troubleshooting.md)
