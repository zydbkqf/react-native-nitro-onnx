# Android — SM8750 (`8328271a`)

## Environment

- Device: M786BC / warsaw, SoC SM8750, arm64-v8a, Android 17 / SDK 37,
  kernel 6.6.118-android15, SELinux Enforcing, security patch 2026-09-01.
- ORT 1.28.2. Two closures:
  - **plain** (`runtime-android`): `cpu`, `nnapi`, `xnnpack`.
  - **QNN** (`runtime-android-qnn`): `cpu`, `xnnpack`, `qnn`; no NNAPI symbol.
- QAIRT 2.40.0 / QNN API 2.30.0; HTP backend build
  `v2.40.0.251030114326_189385`, `HTP_QTI_AISW` backend id 6; v79 skel.
- Probes run from `/data/local/tmp` or the scratch RN host `com.test`; not
  packaged into any shipped artifact.

## Core wrapper regression (plain closure)

| Test binary | Cases | Result |
| --- | --- | --- |
| `test_serialized_session` | 4-thread concurrent `run()`, peak in-flight = 1 | PASS |
| `test_core` | dtype / tensor validation / buffer-only / provider list / fallback / QNN option mutex / strict mode / execution-state classification; fixture suite ep_supported / ep_unsupported / ep_mixed on CPU | PASS |
| `test_concurrency` | same-session concurrent Run; multi-session; Run/destroy boundary; moved-from metadata | PASS — 4 threads × 3 rounds = 20 Runs, 0 errors |

Provider / error-path behavior: optional unavailable QNN is stripped and retried
on CPU; required unavailable provider throws `ProviderUnavailable`; unknown
provider, duplicate provider, illegal optimization level and illegal log
severity reject before ORT with `InvalidArgument`; strict mode conflicts with an
explicit CPU EP and is rejected up front; a strict-mode failure is not retried
as relaxed.

## QNN HTP probe (independent, ORT layer)

- Full init chain: `LoadBackend` / `InitializeBackend` / `CreateDevice` /
  `CreateContext` all succeed; `QnnContext_create done`.
- `ep_supported` (1-node MatMul) on HTP: 1/1 node on QNN EP, CPU and QNN L2
  both 0.375000, `rel=0.000000` → `cpu-qnn-aligned`.
- `ep_mixed` (2 nodes): 1 partition / 1 node on QNN, rest CPU, aligned `rel=0`.
- `ep_unsupported` relaxed: session comes up, aligned `rel=0`; io attribution is
  not node-level evidence.
- `ep_qnn_unsupported` (MatMulInteger INT8→INT32) with `--backend htp --strict`:
  QNN partition 0, session creation fails (exit 7), message: nodes assigned to
  the default CPU EP but CPU fallback is explicitly disabled.
- `listProviders` in the QNN closure: CPU / XNNPACK available=1; QNN available=1
  (Ready); CoreML unavailable (Apple-only); NNAPI unavailable (not compiled).

## Text model × EP matrix (`core::Session`, dummy input)

Seven synthetic graphs (nli / cls / ner / pos / rerank / encoder / dep):

- Plain closure: 7/7 `align=ok rel=0` across cpu / xnnpack / nnapi.
- QNN closure: cpu 7/7 ok `rel=0`; qnn htp 7/7 ok `rel=0`.
- Accelerator `activeProviders()` is `CPUExecutionProvider` on every graph:
  integer-id graphs are not taken over by NNAPI / QNN / XNNPACK; they fall back
  to CPU without crashing.

### bert_ner (quantized, 109 MB, 1516 nodes)

| EP | Result | Warm (p50) |
| --- | --- | --- |
| cpu | aligned `rel=0` (real tokenizer input also `rel=0`) | 6.79 ms |
| xnnpack | **SIGSEGV on first Run** (12 attention Softmax partitioned to XNNPACK; crash in rmax reduction ukernel) | — |
| nnapi | CPU fallback, aligned `rel=0` (real tokenizer input `rel=0`) | 16.96 ms |
| qnn htp | CPU fallback, aligned `rel=0` (real tokenizer input `rel=0`) | 8.50 ms |

The Text config layer filters XNNPACK for text models, so this crash path does not
run in a shipped text build.

## Speech model baseline (dummy input, `P3-end.md` §6.1)

Six upstream sherpa-onnx models, synthetic zero/0.01 input, batch=1, T=30. The
table below records partition and alignment; these are wiring / shape / path
checks, not task-accuracy results.

| Model | CPU | XNNPACK | QNN HTP |
| --- | --- | --- | --- |
| joiner fp32 (1.0 MB) | aligned, 3/0 | aligned, 1/2; warm 0.10 vs CPU 0.03 ms | aligned, 0/3 |
| joiner int8 (253 KB) | aligned, 3/0 | aligned, 0/3 | aligned, 1/7 |
| vad int8/uint8 (213 KB) | aligned, 151/0 | aligned, 0/151 | **diverged** (prob rel=39.68); needs real audio / real initial state |
| whisper-enc fp32 (36.7 MB) | aligned `rel=0`, 186/0 | aligned `rel≈1e-6`, 3/194 | **execution-failed** (mixed-partition dynamic Reshape shape mismatch) |
| whisper-enc int8 (12.6 MB) | aligned, 167/0 | aligned, 0/167 | **execution-failed** |
| campplus fp32 (27.6 MB) | aligned `rel=0`, 1621/0, warm 6.83 ms | aligned `rel=0`, 0/1621, warm 9.14 ms | aligned `rel=0`, 54/1142, warm 169.90 ms (~25× CPU; not an acceleration win) |

## Lifecycle / memory / concurrency (bert_ner)

- A single session repeated load/unload ×3: RSS stabilizes ~49 MB, fd stays 4
  (CPU closure) / 5 (QNN closure, one extra backend/skel handle), no fd leak.
- B four concurrent sessions: parallel Run `runErrors=0`; peak RSS ~482 MB CPU /
  ~481 MB QNN; after destroy RSS ~62–65 MB (ORT arena retention, not counted as
  a native handle leak).
- C same-session concurrent Run: 4 threads × 3 rounds = 12 Runs, 0 errors in
  both closures. Public contract still does not promise ORT same-session
  reentrancy; callers serialize.
- The bert_ner nodes fall back to CPU on HTP, so this run does **not** measure
  HTP context memory; see `P3-end.md` §6.4.

## Seq2seq / KV-cache / decode (constant-weight toy graphs)

- gec-tiny and gec encoder-decoder links: CPU / NNAPI / QNN HTP all aligned
  `rel=0` on hidden states, per-step logits, generated ids equal.
- KV-cache tensor path: past/present K/V rel=0, cache length 1→2→3, ids equal,
  on all three EPs.
- Beam search (width 2) and temperature/top-k sampling: retained K/V bytes match
  the theoretical linear value; beam sequences match CPU; sampling only checks
  legal ids and cache growth. Long-output memory: cache bytes linear in steps ×
  beams, KB-level RSS growth, no unbounded inflation; QNN HTP 128 steps no crash.

## RN probe (`~/Projects/test`, `com.test`, P46)

- QNN-closure debug APK: `libonnxruntime.so` 22,917,256 B (QNN build); five QNN
  side libraries in `lib/arm64-v8a/`; v79 skel in `assets/qnn/`, unpacked to
  `files/qnn/` at runtime.
- Eight scenarios (baseline / cpu / coreml / [coreml,cpu] / xnnpack guard / qnn /
  list-wins / unknown-reject) all PASS, `SUMMARY provider-probe failed=0`; qnn
  scenario score 0.731059, drift 0.00e+0.
- HTP backend bring-up evidence appears only in the qnn scenario window: fastrpc
  domain 3 user PD created, v79 skel remote handle opened in cdsp
  (`error_code 0x0`), dspqueue created. dspqueue method 3 returns `0x80000414`
  (queue negotiation unavailable, CPU-side queue fallback); non-fatal.
- Boundary: toy-cls is an INT64 integer-domain graph; even with QNN mounted the
  nodes fall back to CPU. This run proves the text JS entry reaches the QNN EP and
  completes HTP init / skel load, not that nodes ran on HTP.

## Open boundaries on this device

- Strict + QNN init-failure path (factory registered, HTP backend init fails)
  needs a partial-closure real device; not covered here.
- Long-run thermal / throttling observation, NNAPI session memory, HTP-resident
  model context memory, real long-context KV cache: not covered.
- Real mel/audio and real text task metrics (VAD divergence, NER F1, GEC
  correction rate) not judged on dummy inputs.
