# @react-native-nitro-onnx/core

The C++ layer between the Nitro code packages and ONNX Runtime's C API. It owns the
runtime environment, session lifecycle, tensor creation, model metadata and execution
provider selection. It has no JavaScript entry point and no Nitro objects: text and
integration code link it from their own C++ code.

The native session face lives here too: `nitro_onnx/session/native_session.hpp` exposes
a synchronous `NativeSession` and `coreBackedSession(core::Session)`. It is a C++
interface only — there is no Nitro spec — so `vision` and `integration` orchestrate
inference without an ArrayBuffer round trip, and `OnnxVision.createDetector()`,
`createOcr()` and `createSegmenter()` own the wrapped session internally.

The part that never touches ONNX Runtime — dtype definitions, `Error`, parallel
helpers, `TensorView` / `NativeResult` and the native API version — is built as the
`nitro_onnx_core_common` target in `common/`. Packages that never run a model add
that subdirectory directly, so an image-only CMake build never resolves ONNX
Runtime.

## Surface

| Area | Surface |
| --- | --- |
| `Environment` | Process-wide, created lazily, deliberately never destroyed |
| `Session` | Load from path or memory, run synchronously, report metadata |
| `SessionOptions` | Thread counts, graph optimization, per-session log level, config entries, EP preference, optional profiling prefix |
| `Tensor` | Move-only, zero-copy inputs, owned outputs, strict metadata validation |
| `ModelMetadata` | Names, element types, shapes, dynamic dimensions, symbolic names |
| Execution providers | CPU, XNNPACK, CoreML, NNAPI, QNN with device probing and a single registration path |
| `Allocator` | Internal only: the default OrtAllocator for names and type info |
| Async execution | Out of scope. The calling Nitro package wraps `run()` in its own thread |
| Profiling | Diagnostic only: an optional file prefix enables the ORT trace; `finishProfiling()` ends it and reads the trace back, and `executionEvidence()` exposes the per-EP node-level placement |

## Contracts

**Public headers contain only the standard library.** `OrtSession`, `OrtValue` and
friends live in `.cpp` files behind `detail` types. Do not add an accessor that returns
an ORT handle; that would defeat the layer.

**Everything is move-only.** `Tensor` and `Session` can be moved across threads, which
is what a worker-thread pipeline needs, but not copied. ONNX Runtime objects have no
thread affinity; destroying one while a `run()` is in flight is still the caller's bug.

**Ownership differs by tensor source:**

| Tensor source | OrtValue handle | Tensor buffer |
| --- | --- | --- |
| `Tensor::fromData()` | owned by core | borrowed from the caller, not copied |
| `Session::run()` output | owned by core | owned through the OrtValue |

The caller must keep the input buffer alive and unchanged until `run()` returns. Core
never writes it, and `data()` only returns `const void*` so an output cannot be
modified by accident.

**`fromData()` validation:**
- null data is rejected unless the tensor has zero bytes;
- `bytes` must equal `product(shape) * elementSize(dtype)`, with overflow checks;
- negative dimensions are rejected (`-1` exists only in model metadata);
- an empty shape is a scalar (rank 0, one element);
- a dimension of `0` is accepted and yields `byteSize() == 0`;
- bool uses ONNX Runtime's layout: one byte per element, non-zero means true.

**Not supported:** String, BFloat16, Complex, Float8, Sequence, Map, Optional and
Sparse tensors. A model input/output using one of them fails with `UnsupportedType`
instead of being partially parsed.

**`activeProviders()` is informational, not an audit.** It reports the execution provider
devices ONNX Runtime attributes to the model's *inputs and outputs*
(`SessionGetEpDeviceForInputs/Outputs`). A model partitioned between QNN and CPU may
list both, and an intermediate partition is not attributed. An empty list means ONNX
Runtime exposed no device for the session.

**Node-level evidence needs an explicit `finishProfiling()`.** When a profiling prefix
was set, call `finishProfiling()` to end the ORT trace and read it back; it is idempotent
and a no-op when profiling was disabled. `executionEvidence()` then reports one entry per
requested non-CPU EP:
- `NotCollected` — profiling was disabled, or it has not been finished yet. Distinct from
  a trace that exists but could not classify the placement.
- `AssignmentNotVerified` — a trace existed but the placement cannot be proven: another
  non-CPU EP shares nodes, some node has no provider, or the trace could not be read back
  or parsed. The failure reason is in `reason`.
- `CpuOnly` / `EpOnly` / `Mixed` are reported only when every node is attributed and the
  partition matches that explicit case. A graph wholly on another accelerator (e.g.
  XNNPACK) is not reported as `CpuOnly`, and a target EP beside another accelerator is
  not reported as the target+CPU `Mixed`.

The read-back is diagnostic: a trace above the size limit, or any ORT/parse failure, marks
the evidence unavailable instead of breaking teardown.

**Moved-from objects throw.** A moved `Tensor` or `Session` may only be destroyed or
assigned to; `dtype()`, `shape()`, `byteSize()`, `data()`, `metadata()`,
`activeProviders()`, `finishProfiling()`, `executionEvidence()` and `run()` throw
`InvalidArgument` instead of dereferencing a null pimpl.

**The environment is leaked on purpose.** It has to outlive every session, and
destroying it during static destruction races with other global destructors. Its log
level is fixed at `Warning` when it is created; ONNX Runtime 1.28 has no API to change
it. Use `SessionOptions::logSeverity` for per-session verbosity.

**No cancellation.** `RunOptions` is intentionally absent: cancelling a run
involves races between `RunOptionsSetTerminate`, the running `run()` and session
destruction that are not defined yet. Cancellation lands together with the thread pool.

## Execution providers

`listProviders()` returns the five providers this layer can configure, with
`available` describing the device right now rather than what was compiled in:

- `CPUExecutionProvider` — always available.
- `XNNPACKExecutionProvider` — available when the runtime was built with XNNPACK. No
  device or external library is involved; the probe appends the provider to a
  throwaway session options and checks the status.
  Option: `intra_op_num_threads` (`0` keeps the session thread count).
- `CoreMLExecutionProvider` — Apple only, requires a build that compiled CoreML in.
  On iOS the legacy factory takes a flags integer only: the `ModelFormat` option is
  translated to its flags bit (`MLProgram` sets the CreateMLProgram bit), any other
  CoreML key/value is rejected up front (`InvalidArgument`), and the standalone
  probe reports the provider unavailable with the unsupported entry in `reason`.
  The macOS name-based factory applies the bare CoreML option keys verbatim.
- `NnapiExecutionProvider` — Android only, requires the provider compiled in and
  `libneuralnetworks.so` loadable.
- `QNNExecutionProvider` — Android only. The probe is staged rather than a
  "two libraries exist" test: provider compiled in or exposed as an `OrtEpDevice`,
  `libcdsprpc.so` loadable, `libQnnHtp.so` / `libQnnSystem.so` locatable (APK or vendor
  image), and an HTP skel available either from the vendor image or because the app
  already set `ADSP_LIBRARY_PATH`. QNN version compatibility is **not** verified — the
  shipped libraries expose no symbol-level version API — and every ready probe logs
  that once, so no caller reads `available: true` as "versions match". A backend and
  system pair loaded by soname is reported as one vendor directory only when it
  actually resolved to a single vendor version directory; otherwise the common origin
  stays unknown instead of being assumed.
  Core sets `ADSP_LIBRARY_PATH` only when it is unset (an empty value counts as unset),
  and logs the change; when the app set a real value first, core keeps it.
  A non-empty `ADSP_LIBRARY_PATH` is not accepted as proof of a skel: every `;`-separated
  entry is opened and must contain a `libQnnHtpV*Skel.so`, otherwise the provider is
  reported unavailable.
  Vendor libraries found by path must also pass a real `dlopen` in this process — file
  existence alone reports unavailable (vendor namespace / SELinux). When QNN is used
  through such an absolute path, core injects `backend_path=<absolute>` so the provider
  loads exactly the libraries the probe verified — but only when the caller set neither
  `backend_path` nor `backend_type`, because ORT rejects the two keys together.
  A caller-provided `backend_path` is authoritative: core probes that library instead of
  requiring its own vendor discovery. `libQnnSystem.so` is checked the way ORT resolves
  it — an absolute `backend_path` must have the system library beside it and that file
  must load, while a bare soname is resolved with `dlopen("libQnnSystem.so")` instead of
  a filesystem lookup. A skel must still be reachable via `ADSP_LIBRARY_PATH`. Required
  QNN with an unusable custom path throws; optional QNN follows the normal
  downgrade/fallback path.

Names must match exactly after removing `_`, `-` and spaces: `qnn`,
`QNNExecutionProvider`, `qnn_execution_provider` are the same provider, while
`notqnn`, `qnn_custom` or `my_cpu_provider` are rejected with `InvalidArgument`
instead of being accepted by substring. Registration uses one path:

1. the name-based append (`SessionOptionsAppendExecutionProvider(options, "XNNPACK", ...)`)
   for XNNPACK, which has no dedicated factory symbol and no device in 1.28;
2. `GetEpDevices()` + `SessionOptionsAppendExecutionProvider_V2()` when the provider
   exposes a device (QNN, and any other provider that registers this way), with the
   preference's options forwarded verbatim as provider options;
3. the legacy factory (`OrtSessionOptionsAppendExecutionProvider_CoreML/Nnapi()`) when
   the provider has no device (CoreML and NNAPI in 1.28);
4. CPU is appended last unless the list already names it.

`required` means only that an unavailable provider, a failed initialization or a
rejected provider option fails construction. It does **not** promise the provider runs
every node; ONNX Runtime may still place unsupported nodes on CPU. With
`required: false` an unavailable provider logs one line and degrades to the next entry
or CPU.

Optional providers are also retried at session level. Some providers only fail inside
`CreateSession()` (QNN device initialization, CoreML specialization), which no
append-time check can see. When session creation fails **and** the error names a
provider (generic "provider", the raw preference name, the canonical name or the short
alias such as `qnn`), core retries after skipping providers: a failure that names one
provider drops only that provider; a generic provider failure drops every remaining
optional provider. `required` providers are never dropped. Errors that do not mention a
provider — a corrupt file, an unsupported operator — are reported immediately, without a
meaningless CPU retry. This classification is best-effort because ONNX Runtime exposes
no structured error kind.

## Wiring

iOS: the core is its own pod / SwiftPM target so it is compiled once and shared by
every consumer. CocoaPods consumers declare `s.dependency "RNNitroOnnxCore"`.

Android: since 0.3.16 the core is its own Gradle module (`android/build.gradle`) that
builds `libNitroOnnxCore.so` and publishes it as the prefab package
`react-native-nitro-onnx_core` (one CMake target, `NitroOnnxCore`). Consumers do not
compile core sources; they link the shared library:

```cmake
find_package(react-native-nitro-onnx_core REQUIRED CONFIG)
target_link_libraries(${PROJECT_NAME} PRIVATE react-native-nitro-onnx_core::NitroOnnxCore)
```

Gradle side the consumer adds `implementation project(':react-native-nitro-onnx_core')`
and guards it with a readable exception, because autolinking only walks the app's
direct dependencies — an app that installs `vision` without `core` gives no module.

Why a shared library rather than a static target compiled into each consumer: `core`
owns the process-wide state, and there must be exactly one copy of it. Two modules
statically embedding core would give two ORT `Environment` objects, two `EpRegistry`
instances (QNN initializes its HTP context once per process) and `typeid` across the
boundary would stop matching, so a `core::Session` created by one module could not be
handed to another. Single-threaded JS serialization is not enough: camera frames enter
native from another thread. Session admission control has to live next to the sessions,
which means one native library.

The cost, accepted deliberately: ABI becomes a runtime concern, so every package must
resolve to the same `core` version — two differently-versioned copies of the same
`libNitroOnnxCore.so` under `node_modules` both load and the second one's symbols win.
Keep the versions pinned exactly, and use `core/version_check.hpp` at load time:
`NITRO_ONNX_CORE_EXPECTED_VERSION` is read from this package's `package.json` during
the consumer's CMake configure, `assertApiVersion(tag)` compares it with
`core::nativeApiVersion()` from the resolved library, logs a mismatch and traps in
debug builds. It is a no-op when the macro is absent, so statically linked builds
(iOS pods, host tests) need nothing extra. The empty `NitroOnnxCorePackage` ReactPackage exists
only so autolinking treats `core` as a Gradle project; it registers no modules.

iOS keeps the static pod: a static framework per consumer is fine there because the
linker only pulls the pods that are actually referenced, and pods are compiled once
through the Pods project rather than once per module.

ABI contract: same NDK/Clang, libc++, C++20, exceptions and RTTI on.

## Building and testing

The ORT-free half has its own configure entry point, so the contract tests run on a
machine with no ONNX Runtime:

```bash
cmake -S packages/core/common -B /tmp/core-common-build \
  -DNITRO_ONNX_CORE_COMMON_BUILD_TESTS=ON
cmake --build /tmp/core-common-build
ctest --test-dir /tmp/core-common-build
```

The full CMake project builds standalone on a host with an ONNX Runtime archive. Linkage is
mandatory: configuring without `NITRO_ONNX_ORT_TARGET`, `NITRO_ONNX_ORT_LIBRARY` or
`NITRO_ONNX_ORT_SHARED_DIR` fails at configure time instead of at link time.

```bash
cmake -S packages/core -B /tmp/core-build \
  -DNITRO_ONNX_CORE_BUILD_TESTS=ON \
  -DNITRO_ONNX_ORT_LIBRARY="$PWD/packages/speech/thirdparty/sherpa-onnx/lib/libonnxruntime.a" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/core-build
NITRO_ONNX_TEST_MODEL="$PWD/packages/speech/android/src/main/assets/silero_vad.onnx" \
  /tmp/core-build/nitro_onnx_core_tests
```

Without `NITRO_ONNX_TEST_MODEL` the model tests are skipped and only the tensor,
metadata-independent and provider-list checks run. The silero fixture covers dynamic
dimensions, an int64 input, several outputs and a real CPU inference.
