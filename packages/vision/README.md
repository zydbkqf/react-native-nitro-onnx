# @react-native-nitro-onnx/vision

The image layer that feeds ONNX Runtime sessions. It owns pixel formats, buffers,
views, geometry and preprocessing, and it does not depend on ONNX Runtime: the
integration layer bridges a `TensorBuffer` to `core::Tensor::fromData` at the
call site.

Two faces, one implementation: a Nitro binding (`Image`, `ImagePipeline`,
`ImageCodec`, `NitroOnnxVision`) for JavaScript, and an opaque native API
(`NativeImage` / `NativePipeline`) for a package that orchestrates preprocessing
without a JS round trip.

## P1 scope

| Area | P1 |
| --- | --- |
| `PixelFormat` / `PixelFormatInfo` | Gray8, RGB888, BGR888, RGBA8888, BGRA8888, I420, NV12, NV21 |
| `ImageView` / `MutableImageView` | Fixed-size borrowed views with per-plane stride, trivially copyable |
| `ImageBuffer` | Owns memory; `alloc` with aligned row strides, `adopt` for zero-copy platform buffers |
| `ImageGeometry` | 2x3 scale+translation, source is always the image handed to `apply()` |
| `PreprocessPlan` | Crop / Resize (Stretch, Fit, Fill) / Normalize / layout, single public entry |
| `TensorBuffer` | Contiguous aligned Float32 storage, bridged by the caller |
| Decoders | JPEG, PNG, WebP built in; HEIC identified here, decoded by the platform layer |
| Not in P1 | GPU preprocessing, video, enhancement, rotation/shear/perspective, Lanczos, Area upscale, batch > 1 |

## Contracts

**Dependency boundary.** Vision links `nitro_onnx_core_common` only — the ORT-free
half of core, published as its own pod / SwiftPM product — and must not include
`thirdparty/onnxruntime/include`, `core/tensor.hpp`, `core/session.hpp` or
`core/environment.hpp`. The CMake target fails the configure step if ONNX Runtime
leaks into its link or include interface. Errors are `vision::Error`, not
`core::Error`.

**Views borrow, buffers own.** `ImageView` never owns memory. Nothing returns a
view into a temporary. `TensorBuffer` handed to `core::Tensor::fromData` must
outlive `Session::run()`.

**Geometry describes what executed.** Matrix coefficients come from the realised
output extents, never from the requested scale. A plan's crop is folded into the
matrix, so detection boxes map back to the original image.

**Threading.** A compiled `PreprocessPlan` is immutable and safe to use from
several threads, each with its own destination buffer. Frame pacing (debounce,
throttle, drop-frame) belongs to the caller, not to the plan.

**Alpha order.** With `AlphaAssociation::Premultiplied` and `AlphaMode::Drop`
the resample happens in premultiplied space, then unpremultiply, then the alpha
plane is dropped, because unpremultiplying first would drag semi-transparent
edges towards black. A straight-alpha source keeps its edge leakage: that is a
documented limitation, not a stride or interpolation bug.

**YUV.** The colour matrix must be supplied explicitly (`ColorMatrix` has no default: camera metadata is often missing and a wrong guess shows as a colour shift, not an error). On the 8-bit path (`apply()`) I420 / NV12 / NV21 convert to RGB at full resolution before any resize, because resampling three planes with different extents would fold chroma subsampling into the interpolation weights; chroma is upsampled nearest-neighbour. `applyToTensor()` does not: the fused kernel samples luma and chroma at their own coordinates for each output pixel, with chroma left-aligned horizontally and sited half a chroma row lower (§8.3 of the P2 baseline), so no full-resolution RGB intermediate exists and Area interpolation over subsampled data stays on the two-stage path.

**HEIC.** `identify()` recognises the ISO-BMFF brands, and `decode()` throws
`UnsupportedOperation` pointing at ImageIO / ImageDecoder rather than pretending. The platform decoder's result comes back through `ImageBuffer::adopt`.

**`apply()` vs `applyToTensor()`.** `apply(src, dst)` writes an 8-bit
`ImageBuffer`; `applyToTensor(src, dst)` writes Float32 in the model's layout and
normalisation. They share one plan and one geometry, but not one code path:

- `applyToTensor()` runs a single fused kernel from source pixels to Float32 —
  sample, channel map, mean/std, layout — for the common cases: up to four
  channels, no alpha premultiply/unpremultiply, no grey output, and no Area
  interpolation over a subsampled source. The kernel is the same scalar one the
  reference tests pin down (`-ffp-contract=off` oracle, `1e-5` tolerance), and it
  is parallelised with `core::parallelFor`.
- Everything else falls back to materialising an 8-bit image with `apply()` and
  converting it in a second pass: grey output, premultiplied + drop, alpha→grey,
  Area over I420/NV12/NV21.

**Allocations.** Neither entry point allocates its destination; the caller
reuses it. The fused path allocates nothing per frame. The two-stage path
allocates one 8-bit scratch image, which is where a per-thread pool would help
next.

## JS API

```ts
const vision = getOnnxVision();
const pipeline = vision.createImagePipeline();

await pipeline.initialize({
  input: { width: 1920, height: 1080, format: "bgra8888" },
  output: { width: 640, height: 640, format: "rgb888", layout: "nchw" },
  resizeMode: "fit",
  interpolation: "bilinear",
  normalize: { meanNormalized: [0.485, 0.456, 0.406], stdNormalized: [0.229, 0.224, 0.225] },
});

const tensor = await pipeline.process(image);
session.run({ input: tensor });        // plain struct, no conversion
```

`initialize` is `PreprocessPlan::compile`: the plan is compiled once, so
`process` only samples. `ImageTensor` is a plain object (`shape` / `dtype` / `data`) whose `ArrayBuffer`
wraps the native 64-byte-aligned tensor buffer — no copy on the way out, and no
copy when a core session takes it back (Nitro recognises the buffer's native
state and returns the same pointer).

That only holds for buffers vision produced. A `JSArrayBuffer` handed in from
JS is JS-thread-only: its `data()` throws on any other thread. So every byte
that originates in JS is consumed or copied on the JS thread before work is
dispatched — `decode(bytes)` and `createImage(pixels)` copy there, and
`session.run` copies only inputs that are not native-backed.
`process()` returns a buffer that wraps the preprocessed tensor memory, not a
copy of it, so `session.run` borrows those bytes instead of staging them again.

`processInto(image, dst)` splits on ownership: a `dst` from JS is JS-thread-only,
so the frame is preprocessed on the JS thread and the call returns an
already-resolved promise — writing into JS memory from a worker would be faster
and wrong. A `dst` that came from an earlier `process()` is native, so the
worker writes straight into it with no intermediate copy.

## iOS packaging

CocoaPods: `NitroOnnxVision.podspec`. Swift Package Manager: `Package.swift`.
Both compile the same C++ sources; the autolinking file nitrogen generated adds
the spec sources and the pod dependency on `NitroModules`.

The pod is named after `nitro.json`'s `iosModuleName`, not after the repo's
`RNNitroOnnx*` family: generated headers are included as
`<NitroOnnxVision/HybridImageSpec.hpp>` by the packages that compose this one,
and CocoaPods exposes public headers under the pod's own name. SwiftPM gets the
same two prefixes from `nitrogen/spm/include`, a directory of committed links to
`include/` and `nitrogen/generated/shared/c++/`.

**In-process decoding is not part of the iOS targets.** The vendored JPEG/PNG/WebP
codecs in `thirdparty/` are built by CMake because their headers (`jconfig.h`,
`pnglibconf.h`) are generated at configure time; a podspec cannot express that
without a prebuild step, so those platforms get pixels straight from ImageIO /
`CVPixelBuffer` through `createImage`, which is the path the P2 plan targets
anyway. Desktop and the test suite keep the codecs. `Decoder.cpp` is still
compiled on iOS so `vision::decode` exists for `CodecObject`; without the codec
macros it reports the format as unsupported.

**The production source set is explicit.** Both manifests mirror `VISION_SOURCES`
in `CMakeLists.txt` instead of globbing `cpp/`: `cpp/bench` has its own `main()`
and `cpp/internal/scalar_reference.cpp` is the correctness oracle, which must be
linked only into the reference tests. A `cpp/internal/*.cpp` glob silently pulled
both into a shipping build.

## Build

```
cmake -S packages/vision -B build-vision -DNITRO_ONNX_VISION_BUILD_TESTS=ON
cmake --build build-vision
ctest --test-dir build-vision
```

No third-party runtime is needed for the P1-A tests. The decoders add
libjpeg-turbo, libpng and libwebp, with full licence text under
`THIRD_PARTY_LICENSES/` and entries in the root `NOTICE`.

## Design notes

The working design document lives in `dev/p1-design.md`, which is git-ignored:
it is a local note, not a published contract.
