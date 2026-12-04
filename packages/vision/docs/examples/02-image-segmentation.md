# 2. Image Segmentation (YOLOv8/v11-seg)

Run an instance-segmentation model and read boxes plus per-instance cropped masks.

## Code

```ts
import { getOnnxVision, type Segmentation } from "@react-native-nitro-onnx/vision";

const vision = getOnnxVision();
const segmenter = vision.createSegmenter();

await segmenter.loadFromFile(modelPath, {
  labels: ["person", "bicycle", "car" /* ... */],
  scoreThreshold: 0.35,
  maskThreshold: 0.5,
});

const image = await vision.decodeFromFile(imagePath);
const segments: Segmentation[] = await segmenter.segmentImage(image);

for (const s of segments) {
  const mask = new Uint8Array(s.mask);
  // maskWidth x maskHeight, 255 inside / 0 outside, local to the box top-left.
  for (let y = 0; y < s.maskHeight; y++) {
    for (let x = 0; x < s.maskWidth; x++) {
      if (mask[y * s.maskWidth + x] === 255) {
        // Map to source pixels: scale by box.width / maskWidth.
        const sx = s.x0 + (x / s.maskWidth) * (s.x1 - s.x0);
        const sy = s.y0 + (y / s.maskHeight) * (s.y1 - s.y0);
      }
    }
  }
}

segmenter.unload();
```

## Notes

- `mask` is one byte per pixel, cropped to the box; it is **not** a full-frame
  mask. Scale mask pixels by `box.width / maskWidth` and `box.height / maskHeight`
  before overlaying on the source image.
- `outputName` selects the prediction head; `protoOutputName` defaults to the
  second output (prototype head). Override only when the graph names them
  differently.
- `maxMaskExtent` bounds an upscaled mask to keep memory predictable; raise it
  deliberately for high-resolution instances.
