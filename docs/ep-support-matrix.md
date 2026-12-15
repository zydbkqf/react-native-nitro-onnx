# EP support matrix

Status legend (`dev/P3-end.md` §10):

- **passed** — build, execution, correctness and runtime checks required for this tier are done.
- **failed** — a real defect or contract violation was observed.
- **not-verified** — no compatible device or key evidence; must not be read as passed.
- **not-applicable** — explicitly outside this release's supported scope.

"Registered" (compiled in, name resolves) and "executed" (graph ran on this EP)
and "accelerator" (nodes actually ran on ANE / HTP / NNAPI accelerator) are
separate levels; see [`ep-profiling/`](ep-profiling/README.md).

## Platform × EP

| EP | macOS arm64 host | iOS device (arm64) | iOS simulator | Android arm64-v8a plain | Android arm64-v8a QNN variant | Android armeabi-v7a / x86 / x86_64 |
| --- | --- | --- | --- | --- | --- | --- |
| **cpu** | passed | passed | passed | passed | passed | passed |
| **coreml** | registered + fixture aligned; partition **not-verified** | passed (6 tasks aligned rel=0; lifecycle + dual-session ok); CPU/GPU/ANE split **not-verified** | integration only; simulator does not run the Neural Engine — real execution **not-verified** | not-applicable | not-applicable | not-applicable |
| **xnnpack** | compiled, name-append registered | compiled (registration only; no device benchmark in this release) | compiled | compiled; fixtures aligned on SM8750; **failed** on quantized bert_ner (SIGSEGV in Softmax rmax ukernel) — Text layer filters XNNPACK | compiled; fixtures aligned on SM8750 | not-applicable (CPU-only ABI) |
| **nnapi** | not-applicable | not-applicable | not-applicable | compiled; probe/init/降级 path verified; on SM8750 only the NNAPI **CPU reference device** enumerates — accelerator **not-verified** | not-applicable (excluded from the QNN build by the `NodeAttrHelper` duplicate-symbol conflict) | not-applicable |
| **qnn** | not-applicable | not-applicable | not-applicable | not-applicable (not compiled into the plain build) | passed on SM8750 / v79: full HTP init chain, `ep_supported` 1/1 node on HTP, rel=0; other SoCs **not-verified** (SM6435 rejected) | not-applicable |

## Device evidence

| Device | OS / SDK | Closure | Source record |
| --- | --- | --- | --- |
| macOS Apple Silicon host | ORT 1.28.2 dylib | cpu / coreml / xnnpack | `dev/P3-end.md` §2.3 host record |
| iPhone 17 Pro Max | iOS 27.2.1, arm64 | cpu / coreml / xnnpack | `dev/P3-end.md` §2.3 iPhone record |
| SM8750 (`8328271a`, M786BC / warsaw) | Android 17, SDK 37, arm64-v8a | plain: cpu / nnapi / xnnpack; QNN: cpu / xnnpack / qnn | `dev/P3-end.md` §2.2, §2.4, §2.5, §6.1–§6.4, §13.10, §13.11 |
| SM6435 (`8be8d9`, iolite) | Android 16, SDK 36, arm64-v8a | plain cpu closure; text Rust round-trip | `dev/P3-end.md` §13.9; QNN v73 attempt §2.4 |

## Packaging / ABI facts

- `runtime-android` / `speech-android` ship arm64-v8a, armeabi-v7a, x86, x86_64.
  NNAPI and XNNPACK exist only in the arm64-v8a plain build; the other three ABIs
  are CPU-only.
- `runtime-android-qnn` / `speech-android-qnn` ship arm64-v8a only (HTP design
  constraint). They contain cpu / qnn / xnnpack and **no NNAPI** provider.
- NNAPI and QNN cannot share one `libonnxruntime.so` in the current build: both
  static providers define `NodeAttrHelper`. This is a build-integration
  constraint, not an ORT/Android platform limit; re-check after an ORT upgrade.
- The QNN variant ships only the QNN-enabled `libonnxruntime.so` (~8 MB). QAIRT
  user-space libraries (`libQnnHtp*.so`, `libQnnSystem.so`, Stub, Skel) are copied
  from the integrator's own QAIRT SDK at build time via `QNN_ROOT`; npm does not
  redistribute them (QAIRT license).

## What this release must not claim

- **CoreML / ANE**: no node-level partition report distinguishes CoreML CPU / GPU /
  ANE. Do not claim Neural Engine acceleration; "CoreML EP" is the supported
  wording.
- **QNN**: HTP evidence is limited to SM8750 (v79) and small fp32 / toy graphs.
  Other Snapdragon SoCs and v73 are `not-verified` / unsupported on the tested
  device. Do not claim a general NPU win.
- **NNAPI**: the tested device enumerates only the NNAPI CPU reference device.
  Do not claim NNAPI accelerator (GPU/NPU) execution; NNAPI is a compatibility
  path and is deprecated from Android 15.
- **XNNPACK**: it is a CPU-side operator kernel optimization, not an independent
  hardware backend. Do not claim XNNPACK beats the plain CPU kernel; on the
  measured speech encoders it did not.
- **Vision**: on-device EP baseline for detection / pose / OCR models is
  `not-verified`; fixtures are not on disk and cannot be reproduced here.
- **`excludedProviders` / fallback node counts** are recorded natively only and
  are not reported to JS yet; no public API claim of querying excluded providers
  or CPU-fallback counts may be made.
