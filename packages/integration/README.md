# @react-native-nitro-onnx/integration

One image in, model tensors out. This package exists because it is the only
place allowed to see both halves of the project:

- `@react-native-nitro-onnx/vision` owns pixels and refuses to include
  `core/session.hpp`;
- `@react-native-nitro-onnx/core` owns ONNX Runtime and never sees an
  `ImageView`.

`runOnImage()` is the single bridge between them, so each half keeps its
dependency guard intact.

```cpp
const vision::PreprocessPlan plan = vision::PreprocessPlan::compile(image.view(), options);
vision::TensorBuffer scratch = vision::TensorBuffer::alloc(plan.output().shape, plan.output().dtype);

// One buffer per worker, reused every frame: this path allocates nothing.
std::vector<core::Tensor> outputs =
    integration::runOnImage(plan, image.view(), scratch, session);
```

## What it adds over calling the two packages yourself

**The input contract is checked before ONNX Runtime sees it.** A plan produces
whatever its options say; a model declares what it accepts. `stageImage()` and
`runOnImage()` compare rank, element type, every fixed dimension and the batch
direction, and throw `core::Error(InvalidArgument)` with a message naming the
input, both shapes and the offending axis — for example:

```
input 'images' declares [1,3,640,640] float32; the plan produces [1,3,224,224]
float32 (axis 2: 640 vs 224)
```

A shape that is a *permutation* of the declared one is reported as a layout
problem rather than as a dimension problem, because NCHW output against an NHWC
model has every size correct and every axis wrong.

**A dimension of -1 is accepted as dynamic**; nothing broadcasts, pads or
infers a batch. A model that fixes the batch at 4 is rejected, because one image
cannot fill it and silently repeating the image is the caller's decision, not
this layer's.

**Only single-input models are driven.** A model with two inputs cannot be fed
from one image; guessing which input the picture belongs to turns a wiring bug
into a plausible number. Use `Session.run` for those.

## Detection: runOnImageDetect

`runOnImageDetect(pipeline, image, scratch, session, options)` is `runOnImage`
plus decoding: preprocess, infer, borrow the chosen output as a `TensorView`,
`models::detectYolo` it with the pipeline's geometry, and return
`std::vector<models::Detection>` whose boxes are already in source pixels. The
pipeline exposes `geometry()` for exactly this, so nobody has to keep a second
copy of the plan around to ask it.

It is here rather than in `models` because it is the only package that may see
both halves, and because the dependency should point down: `integration` →
`models`, never back. A rejection from the model layer (wrong rank, a layout it
cannot tell apart, a bad class id) comes back as a `NativeError` status, like
every other failure on this seam.

End-to-end checks are gated on `NITRO_ONNX_TEST_DETECT_DIR`; the graphs come
from `cpp/tests/gen_detect_test_model.py`, which needs only `onnx` (no
`onnxruntime`). Those are synthetic constant-payload graphs: they prove wiring,
shapes, NMS and geometry, not weights.

## JavaScript face

React Native callers compose the two packages in JS rather than through a native
call. That costs one extra tensor copy (native -> `ArrayBuffer`, then
`ArrayBuffer` -> native staging) and avoids a cross-package ABI contract: the
session object would otherwise have to hand its `core::Session` out to another
package.

```ts
import { getOnnxVision } from "@react-native-nitro-onnx/vision";
import { getOnnxSession } from "@react-native-nitro-onnx/session";
import { runOnImage } from "@react-native-nitro-onnx/integration";

const pipeline = getOnnxVision().createImagePipeline();
await pipeline.initialize({ outputWidth: 640, outputHeight: 640, layout: "nchw", /* ... */ });
const session = await getOnnxSession().createSession("models/yolo11n.onnx");

const [detections] = await runOnImage(pipeline, session, image);
```

The same contract guards this path, with one addition: `pipeline.output` is
checked against `session.inputs` **before** `process()` runs. A disagreeing plan
therefore fails without paying for the tensor copy, and the message is the one
the native path would have produced.

## Lifetime

`core::Tensor::fromData` borrows the buffer, and `Session::run` is synchronous,
so a scratch buffer must outlive the call. `runOnImage` takes the buffer by
reference for exactly that reason; if the caller dispatches to a worker thread,
each worker needs its own buffer. `PreprocessPlan` itself is stateless once
compiled, so one plan can be shared across workers.

## Building and testing

```sh
cmake -S packages/integration -B build-integration \
  -DNITRO_ONNX_INTEGRATION_BUILD_TESTS=ON \
  -DNITRO_ONNX_ORT_LIBRARY=<path to libonnxruntime.a or .dylib> \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-integration -j
./build-integration/nitro_onnx_integration_tests
```

The C++ tests cover the input contract and the plan-to-buffer staging, which is
everything up to the session call. The JS contract has its own `node:test` file
(`test/contract.test.ts`) running the same cases, so the two implementations
cannot drift silently.

```sh
cd packages/integration && npm test
```

 They need no model and no runtime binary.
The `session.run` step itself is covered on device, where a real model exists.

Three more binaries need ONNX Runtime and models, and skip when the variable is
unset:

```sh
NITRO_ONNX_TEST_IMAGE_MODEL=/path/to/image.onnx ./build-integration/nitro_onnx_integration_native_tests
NITRO_ONNX_TEST_DETECT_DIR=/path/to/gen_detect_test_model/output ./build-integration/nitro_onnx_integration_detect_tests
```

The real-export check fetches its weights itself rather than assuming they are
already there:

```sh
./cpp/tests/download_real_models.sh /tmp/models      # yolo11n, yolov10n, mobilenetv2-10
NITRO_ONNX_TEST_REAL_MODELS_DIR=/tmp/models ./build-integration/nitro_onnx_integration_real_model_tests
```

YOLO11n (`[1, 84, 8400]`) and YOLOv10n (`[1, 300, 6]`) exercise both detection
contracts with real activations; MobileNetV2 does the classification smoke. The
YOLO11n numbers agree exactly with a numpy decode of the same output, so a
regression in layout probing, NMS or the geometry would show up as a different
box rather than as a different count.

## Native module

`runOnImageNative` is the same chain without JavaScript in the middle:

```ts
const { outputs } = await runOnImageNative(session, pipeline, image, {
  inputName: "",
  outputNames: [],
});
```

`pipeline.process()` never runs, no `ImageTensor` exists, and `session.run()` is
called from the same C++ frame that filled the tensor — which is also how the
staging copy disappears. Outputs still cross into JS, because that is where the
caller reads them; they come out as `ArrayBuffer`s copied once from ONNX
Runtime's memory.

Every call allocates its own scratch tensor, so two frames in flight do not share
a destination. A `Host`-hosted image (pixels owned by JS) is snapshotted on the
JS thread before the worker starts, since its memory is only readable there.

## iOS packaging

`NitroOnnxIntegration.podspec` depends on `NitroOnnxVision` and
`NitroOnnxSession`, so the compose-both-halves target exists as one pod instead
of the app linking each half twice. `Package.swift` expresses the same graph as
path dependencies on `../vision` and `../session` — the layout
`node_modules/@react-native-nitro-onnx/` already has.
