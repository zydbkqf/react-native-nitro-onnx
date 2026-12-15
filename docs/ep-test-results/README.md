# Per-platform test results

Reports grouped by where the run happened. Each entry records what was run, the
result count, and the evidence pointer in `dev/P3-end.md`. Raw probe logs live in
`dev/` (git-ignored scratch) and are not part of the npm tarball.

| Report | Device / OS | Closure | Headline result |
| --- | --- | --- | --- |
| [`host-macos.md`](host-macos.md) | macOS Apple Silicon, ORT 1.28.2 dylib | cpu / coreml / xnnpack | Unit suites green; CoreML/XNNPACK small fixtures aligned, partition not-verified |
| [`ios-simulator.md`](ios-simulator.md) | iOS arm64 simulator | cpu / coreml / xnnpack | Pod builds; provider params verified; x86_64 half shipped via Release asset |
| [`ios-device.md`](ios-device.md) | iPhone 17 Pro Max, iOS 27.2.1 | cpu / coreml | Six tasks CPU↔CoreML aligned rel=0; lifecycle and dual-session concurrency pass |
| [`android-sm8750.md`](android-sm8750.md) | SM8750 (`8328271a`), Android 17 / SDK 37 | plain: cpu / nnapi / xnnpack; QNN: cpu / xnnpack / qnn | Core regression PASS; QNN HTP init chain + 1/1 node on HTP rel=0; speech/text/seq2seq baselines recorded |
| [`android-sm6435.md`](android-sm6435.md) | SM6435 (`8be8d9`), Android 16 / SDK 36 | plain cpu closure | Rust tokenizer round-trip 413 PASS; QNN HTP unsupported on this SoC |

## Result conventions

- `PASS` / aligned means the EP output matched the CPU reference within the
  task-level tolerance recorded in the entry; toy graphs compare bit-exact
  (`rel=0`).
- A probe run that is `SKIP` on a closure where the EP is not compiled is not a
  failure; hardware-unavailable results are marked `not-verified`, never `passed`.
- Probes under `dev/` run from `/data/local/tmp` or a scratch RN host; they are
  not shipped in the packages.
