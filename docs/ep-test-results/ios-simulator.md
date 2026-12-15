# iOS simulator

## Environment

- iOS arm64 simulator; closure `cpu` / `coreml` / `xnnpack`.
- npm ships the arm64 simulator slice only; the x86_64 half is a GitHub Release
  asset merged back by `scripts/sim-x86_64.cjs` postinstall.

## Results

| Check | Result | Evidence |
| --- | --- | --- |
| `NitroOnnxText` pod build | BUILD SUCCEEDED (arm64 simulator workspace) | `P3-end.md` §13.5 |
| Text provider parameter wiring | Verified in the simulator | `P3-end.md` §46 |
| text config-layer XNNPACK guard | On iOS, `provider:'xnnpack'` degrades to CPU without throwing; label/score unchanged | `P3-end.md` §2.3 |

## Known closure limitation

- The x86_64 simulator slice was missing a SherpaOnnx symbol in the earlier
  split; this is the recorded split-design limitation, unrelated to the current
  change. The Intel half is re-cut from the same source snapshot at release time
  (`P3-end.md` §8.1 F1, `release-validation.md`).

## Boundaries not verified on simulator

- The simulator does not run the Neural Engine; no ANE execution claim may be
  based on a simulator run.
- Real-device lifecycle, peak RSS and CoreML artifact cleanup are verified on
  the iOS device report, not here.
