# EP validation records

Cross-package ONNX Runtime execution-provider (EP) validation records for the
`react-native-nitro-onnx` family. These are the release deliverables required by
`dev/P3-end.md` §12: the support matrix, model × EP coverage, per-platform test
results, profiling / node-assignment evidence, and the release validation checklist.

## Files

| File | Contents |
| --- | --- |
| [`ep-support-matrix.md`](ep-support-matrix.md) | Platform × EP support matrix, with the evidence tier and device behind each status |
| [`ep-model-coverage.json`](ep-model-coverage.json) | Machine-readable `EP × model variant × device` coverage, aligned to §3 fields |
| [`ep-test-results/`](ep-test-results/README.md) | Per-platform test reports: host macOS, iOS simulator, iOS device, SM8750, SM6435 |
| [`ep-profiling/`](ep-profiling/README.md) | Node-assignment and profiling evidence per EP; what is and is not captured |
| [`release-validation.md`](release-validation.md) | Release checklist: confirmed evidence, publish-time process items, open items, deferred |

## Evidence rules

- A status is one of `passed`, `failed`, `not-verified`, `not-applicable`
  (`dev/P3-end.md` §10). `not-verified` means missing a real device or key
  evidence; it must never be reported as `passed`.
- "EP appended / registered" is weaker than "EP executed the graph", which is
  weaker than "accelerator (ANE / HTP / NNAPI accelerator) ran the nodes". The
  three levels are recorded separately; no level is inferred from the one below.
- CPU output is the reference for every other EP. Tolerance is recorded per
  dimension (kernel, thread config, ABI) and not collapsed into one number.
- Where node-level assignment cannot be obtained, the record is
  `operator-assignment-not-verified`; no partition percentage is guessed.

## Scope boundary

These records cover the Text and Speech task layers and the core C++ runtime.
Vision detection / pose / OCR models have no reproducible on-disk fixtures in
this repository, so the vision EP baseline is `not-verified` (see
`ep-support-matrix.md`). ONNX Runtime version pinned: **1.28.2**; QAIRT **2.40.0**
(QNN API **2.30.0**) for the QNN variant; sherpa-onnx **v2.0.3**.
