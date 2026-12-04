# 6. Generic Image Embedding: Custom Model, Pooling, Vector Output

Embed images with a ResNet, CLIP vision tower or other image-to-vector model,
including spatial/token pooling and batching.

## Code

```ts
import {
  getOnnxVision,
  type ImageEmbedder,
  type Embedding,
} from "@react-native-nitro-onnx/vision";

const vision = getOnnxVision();
const embedder: ImageEmbedder = vision.createImageEmbedder();

await embedder.loadFromFile(modelPath, {
  maxBatchSize: 8,
  output: {
    // "none" flat [1, D]; "mean" average spatial/token axes; "cls" token 0.
    pooling: "mean",
    layout: "nchw",
    dimensions: 512,
    normalize: true,
  },
});

// Single image.
const image = await vision.decodeFromFile(imagePath);
const one: Embedding = await embedder.embedImage(image);

// Batch: one vector per image, order preserved. Requires a dynamic-batch model.
const many: Embedding[] = await embedder.embedImages([imageA, imageB, imageC]);

console.log("dimensions", embedder.dimensions);
embedder.unload();
```

## Output shapes and pooling

| `pooling` | Accepted tensor | Reduction |
| --- | --- | --- |
| `none` (default) | `[1, D]` or `[D]` | none |
| `mean` | NCHW / NHWC, or `[1, N, C]` | average spatial axes or token axis |
| `cls` | `[1, N, C]` | select token 0 |

## Notes

- Embedding models resize (`stretch`) rather than letterbox; set `input` only to
  override extent, channels or normalization.
- `embedImages` rejects a fixed-batch model even for a one-element list; use
  `embedImage` repeatedly for those.
- `dimensions` mismatch after the first run is rejected; set `output.dimensions`
  when the graph does not declare a static vector length.
- Disable `normalize` only if your downstream metric expects raw vectors; cosine
  comparison then normalizes explicitly.
