# 5. Face Recognition: Five-Point Alignment and Cosine Similarity

Detect faces with landmarks, embed them, and compare with cosine similarity in
JavaScript.

## Code

```ts
import {
  getOnnxVision,
  type Detection,
  type FaceRegion,
  type Embedding,
} from "@react-native-nitro-onnx/vision";

const vision = getOnnxVision();

const faceDetector = vision.createDetector();
await faceDetector.loadFromFile(blazeFaceModelPath, {
  type: "blazeface",
  scoreThreshold: 0.5,
});

const recognizer = vision.createFaceRecognizer();
await recognizer.loadFromFile(arcfaceModelPath, {});

const image = await vision.decodeFromFile(imagePath);
const faces: Detection[] = await faceDetector.detectImage(image);

const regions: FaceRegion[] = faces.map((f) => ({
  landmarks: f.keypoints?.map((k) => ({ x: k.x, y: k.y })),
  box: { x: f.x0, y: f.y0, width: f.x1 - f.x0, height: f.y1 - f.y0 },
}));

const embeddings: Embedding[] = await recognizer.recognizeImage(image, regions);

function cosine(a: Embedding, b: Embedding): number {
  const va = new Float32Array(a.data);
  const vb = new Float32Array(b.data);
  let dot = 0;
  for (let i = 0; i < va.length; i++) dot += va[i] * vb[i];
  return dot; // vectors are L2-normalized by default
}

if (embeddings.length >= 2) {
  console.log("similarity", cosine(embeddings[0], embeddings[1]).toFixed(3));
}

faceDetector.unload();
recognizer.unload();
```

## Notes

- With five landmarks the crop is similarity-aligned to the ArcFace template;
  without a valid landmark set it falls back to scaling the box to model input.
- Landmark order: left eye, right eye, nose, left mouth corner, right mouth
  corner.
- Embeddings are L2-normalized unless `output.normalize` is false; cosine then
  equals the dot product.
- Matching thresholds and any gallery stay in JavaScript; this layer returns
  vectors only.
- `dimensions` reports the expected vector length after load; a runtime mismatch
  rejects the call.
