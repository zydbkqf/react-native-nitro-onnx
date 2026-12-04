# 7. MoveNet Pose Detection

Detect 17 COCO keypoints with a MoveNet model and read them in source pixels.

## Code

```ts
import { getOnnxVision, type Detection } from "@react-native-nitro-onnx/vision";

const vision = getOnnxVision();

const detector = vision.createDetector();
await detector.loadFromFile(movenetModelPath, {
  type: "movenet",
  // MoveNet joints are normalized [0,1] by default.
  coordinates: "normalized",
});

const image = await vision.decodeFromFile(imagePath);
const poses: Detection[] = await detector.detectImage(image);

for (const pose of poses) {
  for (const kp of pose.keypoints ?? []) {
    // kp.name follows COCO, e.g. "left_shoulder".
    console.log(kp.name, kp.x.toFixed(3), kp.y.toFixed(3), kp.score.toFixed(2));
  }
}

detector.unload();
```

## Notes

- MoveNet outputs a single person; the keypoints carry name, x, y and confidence.
- Coordinates come back mapped into the decoded image's space after the plan's
  crop and resize, so overlay them directly on the source frame.
- Keep low-confidence joints out of a skeleton render: filter on `kp.score`.
- `coordinates: "normalized"` is the default for MoveNet; switch to `"pixels"`
  only if your model already emits pixel coordinates.
