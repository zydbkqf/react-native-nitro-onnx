# 1. YOLO Object Detection

Load a YOLO export, decode an image, run detection, and read boxes back in source
pixels.

## Prerequisites

- A YOLO ONNX export (for example a YOLOv8n/v11n detector) that you are licensed
  to bundle or download at runtime.
- A labels list in model output order, if you want readable `Detection.label`.

> The package does not ship model weights. Provide your own model and confirm its
> license before distributing it.

## Code

```ts
import { getOnnxVision, type Detection } from "@react-native-nitro-onnx/vision";

const vision = getOnnxVision();

const detector = vision.createDetector();

await detector.loadFromFile(modelPath, {
  type: "yolo",
  labels: ["person", "bicycle", "car" /* ... */],
  scoreThreshold: 0.35,
  iouThreshold: 0.45,
});

// Or: decode once and reuse the handle with other task objects.
const image = await vision.decodeFromFile(imagePath);
const detections: Detection[] = await detector.detectImage(image, {
  scoreThreshold: 0.35,
});

for (const d of detections) {
  console.log(d.label, d.score.toFixed(2), [d.x0, d.y0, d.x1, d.y1]);
}

// Drop the session when the screen closes.
detector.unload();
```

## Notes

- `x0/y0/x1/y1` are already mapped back through crop and letterbox into the
  decoded image's coordinate space — draw them directly on the source frame.
- `endToEnd: true` applies when the graph already emits `[1, N, 6]` rows
  (YOLOv10-style); a decoded anchor/prediction head does not set it.
- `detectFromFile` decodes and detects in one call; `detectImage` shares one decode
  when you will feed the same frame to a recognizer or segmenter too.
- An inference already in flight keeps its own session snapshot after `unload()`;
  subsequent calls reject until the next `loadFromFile` / `loadFromBytes`.
