# 4. Document Processing: Quad Detection and Warp

Detect a four-corner document quad, then rectify it to a flat RGB image.

## Code

```ts
import { getOnnxVision, type Detection } from "@react-native-nitro-onnx/vision";

const vision = getOnnxVision();

const detector = vision.createDetector();
await detector.loadFromFile(docModelPath, {
  type: "document-quad",
  // Document corners are normalized [0,1] by default.
  coordinates: "normalized",
  scoreThreshold: 0.3,
});

const image = await vision.decodeFromFile(imagePath);
const found: Detection[] = await detector.detectImage(image);

const best = found[0];
if (!best?.quad) {
  console.log("no document quad");
  return;
}

// Output defaults to the quad's longer edges, floored to 1 px.
const rectified = await vision.rectifyDocument(image, best.quad, {
  width: 1024,
  height: 1024,
});

// Feed rectified to the OCR recognizer, save it, or inspect it.
const lines = await ocr.recognizeImage(rectified, [
  { x0: 0, y0: 0, x1: rectified.width, y1: rectified.height },
]);

detector.unload();
```

## Quad accessors

```ts
const q = best.quad;
q.p0; // top-left
q.p1; // top-right
q.p2; // bottom-right
q.p3; // bottom-left

const box = q.toBox("top-left"); // axis-aligned extent
```

## Notes

- `rectifyDocument` returns a fixed-format RGB888 image; convert elsewhere if you
  need another layout.
- A quad built from a box is available via `vision.createQuadFromBox(box, origin?)`;
  `origin` says whether the box's x/y is its top-left or centre.
- Other document heads: `document-mask` (DocTR/DB text regions) and the generic
  `paddle-db` family; configure them under `documentMask` where applicable.
