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

The tests cover the input contract and the plan-to-buffer staging, which is
everything up to the session call. They need no model and no runtime binary.
The `session.run` step itself is covered on device, where a real model exists.
