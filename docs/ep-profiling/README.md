# EP profiling and node-assignment evidence

What this release can and cannot say about where each graph actually ran. The
four-dimension state model (`build` / `runtime` / `execution` / `validation`) is
defined in `dev/P3-end.md` §4.1; this folder records the evidence behind the
`execution` tier.

## Evidence tiers

A run advances through these tiers; a lower tier never implies the one above it:

1. **compiled** — the EP is in the binary.
2. **registered / ready** — factory resolves and a throwaway options append passes
   (or the runtime probe succeeds).
3. **model-compatible** — the EP's capability checker accepts the nodes.
4. **actually used** — node-level assignment evidence (profiling / placement
   report) shows nodes on the EP.
5. **accelerator tier** — for hardware EPs, which concrete device ran the nodes
   (CoreML CPU/GPU/ANE; NNAPI CPU reference / GPU / accelerator; QNN HTP vs QNN
   CPU reference).

ORT 1.28 C API exposes no session-level "appended EP list" and no node-level
partition report in most builds. Where tier 4 or 5 cannot be obtained, the record
is `operator-assignment-not-verified`; no partition percentage or accelerator
claim is filled in by guesswork.

## Per-EP evidence status

### CPU

- Reference EP for every other provider's output comparison.
- Execution: `cpu-only` when no other EP takes nodes; output compared on
  logits / probabilities / embedding cosine / rerank-NLI scores and order /
  seq2seq generated ids.

### CoreML

- Partition source: ORT `GetCapability` placement log on the host probe. The
  1.28 host dylib does not export V2 EpDevice symbols; `activeProviders()`
  input/output attribution is empty.
- iPhone device: six task outputs align to CPU `rel=0`; no report distinguishes
  whether a CoreML subgraph ran on CPU, GPU, or ANE. Tier 5 (ANE) is
  `not-verified`; the release must not claim Neural Engine acceleration.
- `ep-only` is not asserted without node-level evidence.

### XNNPACK

- XNNPACK is a CPU-side operator kernel optimizer, not an independent hardware
  backend; it registers no `OrtEpDevice` on ORT 1.28.
- Placement source: ORT VERBOSE `Node placements` log; there is no independent
  kernel-level execution statistic.
- SM8750 fixtures: supported MatMul 1/1 on XNNPACK; mixed splits one node each;
  unsupported graph 2/2 CPU.
- bert_ner: 12 attention Softmax nodes partitioned to XNNPACK (BFCArena
  reservation pattern in the verbose log); MatMul all stayed CPU. The partition
  loaded, then the first Run SIGSEGV'd in the Softmax rmax reduction ukernel.
- No claim that XNNPACK beats the plain CPU kernel; on the measured speech
  encoders it did not (see `ep-test-results/android-sm8750.md`).

### NNAPI

- Availability: `dlopen("libneuralnetworks.so")` gate, then the legacy C symbol
  `OrtSessionOptionsAppendExecutionProvider_Nnapi` (the generic name factory does
  not register NNAPI in the 1.28 Android closure).
- Device enumeration on SM8750: `nnapi-reference`, Type 2
  (`ANEURALNETWORKS_DEVICE_CPU`); no GPU(3) or accelerator(4) device enumerated.
  Tier 5 = NNAPI CPU reference device. "NNAPI EP works" and "NNAPI accelerator
  ran the nodes" are recorded separately; the latter is `not-verified` on this
  image.
- The ORT log `Discovered OrtHardwareDevice {vendor:Qualcomm, type:0}` is an EP
  device snapshot, not the NNAPI enumerated device list; the two are not
  interchangeable evidence.

### QNN (HTP)

- Partition source: ORT placement log plus QNN backend/device/context bring-up
  logs (`InitializeBackend succeed`, `CreateDevice succeed`, `QnnContext_create
  done`, `QnnGraph_execute done status 0x0`).
- SM8750 / v79: `ep_supported` 1/1 node on HTP, CPU↔HTP `rel=0`; mixed graph
  splits one node to QNN.
- Independent HTP per-node attribution is not collected; node counts come from the
  placement log, not an HTP-side profiling report.
- Text integer-id graphs and bert_ner fall back to CPU even when the QNN EP is
  mounted; those runs do not count as HTP execution.
- Evidence is limited to SM8750 (v79) and small fp32/toy graphs. SM6435/v73 could
  not establish an HTP session (see `ep-test-results/android-sm6435.md`).

## What the public API reports today

- `listProviders()` — runtime availability probe only.
- `Session.activeProviders()` — input/output device attribution; it is **not** a
  full-graph audit and must not be described as actual execution capability.
- `ModelConfig.excludedProviders` — recorded natively (main model path plus
  punctuator / parser / rewriter engines), but not yet reported to JS through a
  provider-info channel.
- No public API returns the CPU-fallback node count or a node-level partition
  report. That reporting is deferred to the provider observability work
  (`dev/P3-end.md` §13.4).

## Profiling artifacts retained

- Warm P50/P95 and create/first-run timings are recorded per model and EP in
  `dev/P3-end.md` §6.1, §6.3, §6.4, §6.5 and mirrored in
  [`ep-model-coverage.json`](../ep-model-coverage.json) where available.
- Long-run thermal / throttling, NNAPI session memory, HTP-resident context
  memory, and real long-context KV-cache memory are not profiled in this release.
