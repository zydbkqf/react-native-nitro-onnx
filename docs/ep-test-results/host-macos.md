# Host — macOS Apple Silicon

## Environment

- ORT 1.28.2 host dylib; providers compiled in: `cpu`, `coreml`, `xnnpack`
  (plus WebGPU in the dylib). No QNN / NNAPI on this platform.
- CoreML and XNNPACK reach ORT through name-based
  `SessionOptionsAppendExecutionProvider`; the legacy CoreML C symbol is iOS-only.
  This ORT build does not export V2 `OrtEpDevice` symbols, so
  `activeProviders()` input/output attribution is empty for both EPs.

## Unit / adapter suites

| Suite | Result | Evidence |
| --- | --- | --- |
| core host `ctest` | 3/3 PASS | `P3-end.md` §13.5 |
| text host | 52/52 PASS | `P3-end.md` §13.5 |
| Rust tokenizer adapter | 8/8 PASS | `P3-end.md` §13.5 |
| text manifest / capability generators | 30/30 PASS | `P3-end.md` §13.5 |
| core pure test sweep | 49/49 PASS | `P3-end.md` §6.3 (NNAPI dlsym fix retest) |

## CoreML probe (host)

- Pure MatMul fixture (1×8→1×4, fp32): CPU baseline and CoreML session on the
  same ramp input, L2 identical, output count equal; `rel=0`.
- Host dylib registration only: `activeProviders()` is empty; no CoreML
  CPU/GPU/ANE split report is available in the C API. This run proves CoreML EP
  integration and mixed inference can run on Apple Silicon host. It is **not**
  ANE evidence, and host and iOS device are two independent acceptance paths.

## Boundaries not verified on host

- Node-level CoreML partition, CPU/GPU/ANE execution tier.
- XNNPACK kernel-level operator assignment; host does not expose an XNNPACK
  `OrtEpDevice`.
- Multi-session create/destroy recycle, repeated load/unload RSS, same-session
  concurrent Run on host EPs.
