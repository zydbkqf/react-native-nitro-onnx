# @react-native-nitro-onnx/session

The JavaScript face of `core::Session`: load a model, describe its inputs and
outputs, and run it with named tensors.

Tensors travel as plain structures (`name` / `dtype` / `shape` / `data`), not as
hybrid objects. That is the same shape the vision package produces, so a
preprocessed image reaches `run()` with no conversion stage in between.

```ts
import { getOnnxSession } from "@react-native-nitro-onnx/session";

const onnx = getOnnxSession();

const session = await onnx.createSession("models/yolo11n.onnx", {
  intraOpThreads: 2,
  executionProviders: [{ name: "coreml" }, { name: "cpu" }],
});

// What the model declares; -1 marks a dynamic dimension.
console.log(session.inputs, session.outputs, session.activeProviders);

const [output] = await session.run([
  {
    name: session.inputs[0].name,
    dtype: "float32",
    shape: [1, 3, 640, 640],
    data: nchwFloat32Bytes,
  },
]);
```

## Boundaries

- **No pixel or geometry code.** Images and preprocessing belong to
  `@react-native-nitro-onnx/vision`; this package only moves tensors.
- **No model files, no global session table.** A session is owned by the caller
  and released when the object is collected. Handles may be used from any thread,
  and concurrent `run()` calls follow ONNX Runtime's own thread-safety contract.
- **Buffers are copied in, copied out.** `run()` copies every input into native
  storage before it dispatches, because a JS-owned `ArrayBuffer` is only
  readable from the JS thread and may be collected while a worker thread works.
  Outputs are written into a native buffer the caller can read once marshalled.

## Building

Inside a React Native app, nitrogen's autolinking adds its generated sources to
the `NitroOnnxSession` target and Gradle/CocoaPods supply the NitroModules and
JSI headers. A standalone build has to be told where those headers are, and
without them only the plain C++ parts compile:

```sh
cmake -S packages/session -B build-session \
  -DNITRO_ONNX_SESSION_BUILD_TESTS=ON \
  -DNITRO_NITRO_MODULES_CPP_DIR=<app>/node_modules/react-native-nitro-modules/cpp \
  -DNITRO_JSI_INCLUDE_DIR=<app>/node_modules/react-native/ReactCommon/jsi \
  -DNITRO_ONNX_ORT_LIBRARY=<path to libonnxruntime.a or .dylib> \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-session -j
./build-session/NitroOnnxSessionTests
```

The tests cover marshalling only (dtype mapping, shape arithmetic, byte-length
agreement). They need no model and no runtime binary, so they run wherever the
tree is checked out.
