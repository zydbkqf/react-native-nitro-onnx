# Platform decode precision baseline

This is the acceptance baseline for cross-platform still-image decoding: iOS
(ImageIO/CoreGraphics) and Android (Kotlin `BitmapFactory`) must agree on
geometry, alpha association and alpha values, but **not** on every RGBA byte.
Requiring byte-identical RGBA would force iOS off CoreGraphics and add
complexity for pixels that contribute nothing to detection.

## Fixture

Synthetic lossless PNG, 256×64, eight 32-pixel vertical bands with constant
alpha and a per-pixel RGB gradient:

| Band | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Alpha | 0 | 1 | 2 | 64 | 127 | 192 | 254 | 255 |

Measured on iOS 27.1 simulator (`PlatformDecode.ios.mm`) and a real Android 16
arm64 device (`VisionImageDecoder`), straight (non-premultiplied) RGBA8888,
per-channel absolute difference.

## Pass criteria

1. **Geometry is exact.** Width, height and EXIF orientation must match on both
   platforms. No tolerance.
2. **Alpha is exact.** Every pixel's alpha byte must match the source on a
   lossless fixture, tolerance 0. This catches compositing onto uninitialised
   memory, which changes alpha on semi-transparent pixels.
3. **Alpha association is straight.** The decoded buffer must be
   non-premultiplied; premultiplication is invisible in the alpha byte but
   darkens RGB. Verify with the semi-transparent bands, not by inspecting one
   opaque pixel.
4. **RGB tolerance is bucketed by alpha.** Per-channel absolute difference:

| Source alpha | Max RGB difference | Observed |
|---|---|---|
| 255 | 0 (exact) | 0 |
| 192–254 | 1 | 1 (254), 1 (192) |
| 64–191 | 2 | 2 (64), 1 (127) |
| 1–63 | `ceil(127.5 / alpha)` | 127 (1), 64 (2) |
| 0 | Ignored; compare alpha only | iOS 0, Android source RGB |

The low-alpha bound is the unavoidable 8-bit premultiplied-round-trip
quantization of `CGBitmapContext`; it is not an unpremultiply bug. Do not
"fix" it by adding another decode path.

5. **Alpha 0 has no defined RGB.** iOS writes 0; Android preserves the source
   RGB. Comparisons normalize alpha-0 RGB to 0. Preprocessing must not read
   colour from fully transparent pixels.

## Orientation

EXIF orientations 2–8 were tested with a synthetic 64×32 transparent PNG whose
stored pixels are inverse-transformed, so applying the tag must reproduce the
upright image:

- Raw straight RGBA from `decodeInto` matches the stored PNG exactly for every
  orientation.
- C++ maps the orientation into the destination `ImageBuffer` by copying four
  bytes per pixel; it does not touch RGB or alpha.
- A 810×1080 bus fixture stored in each orientation produced the same five
  detections (bus score 0.939–0.940) and the same upright box coordinates.

Android uses AndroidX `ExifInterface`; the platform API only handles JPEG/RAW
and would silently drop PNG eXIf. `Bitmap.createBitmap` is not used: its Canvas
rejects the non-premultiplied bitmaps required for straight alpha.

Both platform decoders honour `DecodeOptions::targetFormat` and
`Orientation::Ignore`. ImageIO/BitmapFactory produce straight RGBA8888, then the
native layer converts once to the requested single-plane 8-bit format;
`Ignore` skips EXIF, so Android probes the stored extent and iOS takes the
source image without `WithTransform`. `scaleDenomHint` is rejected when not 1:
JPEG-only sampling has no platform equivalent. Detector asks for RGBA and
preprocessing accepts either layout.

## Scope

These tolerances apply to **lossless PNG** only. JPEG, WebP and HEIC involve
codec-specific colour conversion and lossy compression, so pixel equality is not
meaningful across platforms. Their acceptance is downstream: same detection
count, class ids, score within 0.01 and boxes within a few pixels. Current E2E on
the YOLO11n fixture: five detections for JPEG/PNG/WebP/HEIC, bus score
0.932–0.943 on both platforms.

## Regression rule

A change fails the baseline if any of the following is true:

- Alpha mismatch on any pixel.
- Geometry or orientation mismatch.
- RGB difference exceeds the row for its alpha bucket.
- Alpha-0 RGB is used as evidence of parity in either direction.

Do not tighten the RGB buckets to zero without a demonstrated downstream need.
