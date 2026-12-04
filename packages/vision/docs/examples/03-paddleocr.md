# 3. PaddleOCR Full Pipeline: Detection → Direction → Recognition

Wire a Paddle DB detector, an optional 0/180° classifier, and a CTC recognizer
together over one decoded frame.

## Pieces

- Detector: a `paddle-db` model producing text-line quads.
- Classifier (optional): a 192×48 direction model; `classifierState` shows
  whether it loaded.
- Recognizer: a CTC model with its charset.

## Code

```ts
import {
  getOnnxVision,
  type Detection,
  type TextRegion,
  type TextLine,
} from "@react-native-nitro-onnx/vision";

const vision = getOnnxVision();

const detector = vision.createDetector();
await detector.loadFromFile(detModelPath, {
  type: "paddle-db",
  scoreThreshold: 0.3,
});

const ocr = vision.createOcr();

// Optional direction classifier.
if (clsModelPath) {
  await ocr.loadClassifierFromFile(clsModelPath, {
    labels: ["0", "180"],
  });
}

await ocr.loadFromFile(recModelPath, {
  charset: charset, // dictionary chars in model order, excluding CTC blank
  blankIndex: 0,
});

const image = await vision.decodeFromFile(imagePath);

const lines: Detection[] = await detector.detectImage(image);
const regions: TextRegion[] = lines.map((d) => ({
  x0: d.x0,
  y0: d.y0,
  x1: d.x1,
  y1: d.y1,
  quad: d.quad, // warp the quad instead of the axis-aligned box
}));

const recognized: TextLine[] = await ocr.recognizeImage(image, regions);

for (const line of recognized) {
  console.log(line.text, line.score.toFixed(2), `rot ${line.rotation}`);
}

detector.unload();
ocr.unload();
```

## Notes

- OCR is recognition-only: detection boxes come from your `Detector` (or
  user-supplied regions), so detector and recognizer share the same decoded
  `Image`. There is no file/bytes recognition entry.
- The classifier reloads independently of the recognizer; unloading the OCR object
  releases both slots.
- Recognizer input defaults follow PaddleOCR: RGB, 48 px line height, `x/255`,
  mean/std `0.5`. Set `input.height` / `input.width` if your model differs.
- `rotation` is `0` or `180`; `180` means the classifier flipped the crop before
  recognition.
- `charset` must exclude the CTC blank; `blankIndex` defaults to `0`.
