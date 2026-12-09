# Troubleshooting and Common Errors

Rejections carry a `VisionError` with a stable `code`. Inspect it before treating
every failure as a crash.

```ts
import { VisionError } from "@react-native-nitro-onnx/vision";

try {
  await detector.loadFromFile(path, { type: "yolo" });
} catch (e) {
  if (e instanceof VisionError) console.log(e.code, e.message);
}
```

## Error codes

| `code` | Likely cause | What to check |
| --- | --- | --- |
| `invalid_argument` | Bad buffer/view/option; missing model or input name; index out of range | Path/bytes non-empty; config fields in range; `charset`/`blankIndex` consistent; box and quad coordinates finite |
| `unsupported_format` | Pixel format or container this build does not handle | Source is a supported JPEG/PNG/WebP/HEIC; target format is interleaved 8-bit; YUV is source-only |
| `unsupported_operation` | Valid request outside the contract; provider unavailable or cannot init | Provider exists on this platform/ABI; fixed-batch model not called with `embedImages`; dynamic-batch requirement met |
| `decode_failed` | Container parsed but pixels could not be produced | File not truncated; decoder can read the format; source resolution sane |
| `out_of_memory` | Size overflow or allocation failure | Lower resolution/mask extent/batch size; check device memory; `maxMaskExtent` / `maxBatchSize` |
| `internal` | Invariant broken; package bug | Capture device, build, model, repro steps; do not retry silently in production |
| `timeout` | A JS/native stage did not answer within `timeoutMs` | Raise the stage deadline for slow work, or move the work off the frame path; do not treat it as a package bug |
| `cancelled` | The frame was withdrawn (`stop()` / `release()`) before the stage finished | Expected during teardown and rapid stop/start; drop the result instead of retrying |

## Common symptoms

### Model loads but scores are near zero

- Input channel order, mean/std, resize mode or line height do not match the model's
  training preprocessing.
- Letterbox/fill choice or `padValue` differs from the export convention.
- The model family (`type`) does not match the graph (e.g. a DB model fed to the
  `yolo` decoder).

### "Provider unavailable" on one device

- The requested EP is optional/experimental; CPU is the guaranteed path. Omit the
  provider or let the ordered chain fall back to CPU.
- QNN requires the optional `runtime-android-qnn` package and `QNN_ROOT`; it is not
  installed by default.
- NNAPI is not a default EP; on some SoCs it is slower than CPU.

### `embedImages` / multi-face call rejects

- The model declares a fixed batch dimension; use single-image calls in a loop.
- Batch is supported only when the model input batch axis is dynamic (`-1`).

### Nothing runs after `unload()`

- Expected: an unloaded object rejects inference until the next
  `loadFromFile` / `loadFromBytes`.
- An inference already in flight finishes on its own snapshot; it cannot dangle.

### Android: missing `.so` / wrong ABI

- Confirm the four ABIs shipped from `runtime-android`; with QNN present,
  `arm64-v8a` comes from the QNN package. Do not add a second jniLibs mapping.

### iOS: pod does not link the Nitro module

- Run `bundle exec pod install` after install; verify the vision pod and the
  `nitrogen/generated/ios` autolinking hook are present.

## First-run checklist on a new device

1. App installs and launches without a native linker error.
2. One bundled model resolves to a readable path.
3. A single decode succeeds and reports sane `width` / `height` / `format`.
4. One inference returns a result (even an empty one).
5. Swap/unload does not leave the session holding memory.
