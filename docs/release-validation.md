# Release validation record

Status of the P3 acceptance list (`dev/P3-end.md` §10) at release preparation
time. Items are split into: **confirmed** (evidence on hand, can be written into
the release record), **publish-time process** (capability already verified, run
once when cutting the release), **open** (must be done or marked `not-verified`
before shipping), and **deferred** (explicitly `not-verified` / `unsupported`, do
not block the CPU release).

## Baseline

- Local package versions: 10 packages at `0.3.19`; umbrella
  `react-native-nitro-onnx` and `runtime-ios` at `0.3.18`.
- Registry: `@react-native-nitro-onnx/text` does not exist yet (first publish);
  the others resolve to `0.3.18`. Git tags stop at `v0.3.16`.
- Pinned third-party: ONNX Runtime **1.28.2**; QAIRT **2.40.0** / QNN API
  **2.30.0**; sherpa-onnx **v2.0.3**.
- Internal dependency pins are exact versions; `scripts/check-versions.mjs`
  enforces the invariant (binary packages publish before code packages that pin
  them). On a tag it also checks every pinned version is already on npm.

## A. Confirmed (evidence on hand)

| # | Item | Evidence |
| --- | --- | --- |
| A1 | CPU baseline on host, iOS simulator, iOS device, SM8750, SM6435 | `ep-test-results/host-macos.md`, `ios-device.md`, `android-sm8750.md`, `android-sm6435.md` |
| A2 | CPU-only package does not depend on optional EPs | Plain `libonnxruntime.so` `NEEDED` only `libc/libdl/libm/liblog`; NNAPI/`libQnn*` only string/dlopen references; `P3-end.md` §8.1 |
| A3 | XNNPACK compiled and registered in Android plain, Android QNN variant, iOS | `P3-end.md` §2.2, §8.1 |
| A4 | CoreML compiled and registered; iPhone six tasks aligned rel=0; lifecycle + dual-session concurrency pass | `ep-test-results/ios-device.md` |
| A5 | NNAPI link, API 27 gate / 24–26 downgrade, dlopen-fail unavailable path; dlsym direct-symbol fix | `P3-end.md` §2.5, §6.3 |
| A6 | NNAPI ↔ QNN variant mutual exclusion (current build constraint) | QNN closure has no NNAPI factory symbol; `runtime-android-qnn/README.md`; `P3-end.md` §8.1 |
| A7 | QNN build and dependency closure; SM8750 full HTP init chain; `ep_supported` 1/1 on HTP rel=0 | `ep-test-results/android-sm8750.md`; `P3-end.md` §2.4, §13.10 |
| A8 | QNN `backend_type` / `backend_path` mutual exclusion; strict-mode unsupported-node rejection | `P3-end.md` §2.4, §13.10 |
| A9 | EP ↔ CPU numeric alignment: small fixtures rel=0; bert_ner real tokenizer input CPU/NNAPI/QNN rel=0 | `ep-model-coverage.json` |
| A10 | Mixed execution / fallback / preference order; unknown provider reject; no retry from strict to relaxed | `P3-end.md` §5, §6.2 |
| A11 | Session lifecycle, RSS, fd ownership: bert_ner CPU and QNN closures, repeated load/unload, 4-session concurrency, same-session Run | `P3-end.md` §6.4 |
| A12 | Packaging manifest scan: no `build/`/`.cxx/`/`target/`/runtime-lib leak; only designed-in small assets ship; version checker clean | `scripts/check-pack-manifest.mjs`, `scripts/check-versions.mjs`, `P3-end.md` §8.1 |
| A13 | QNN responsibility boundary: integrator supplies QAIRT at build time; npm does not redistribute QAIRT; QTI license in THIRD_PARTY | `runtime-android-qnn/README.md`; `P3-end.md` §8 |

## B. Publish-time process items (run once at release, no missing capability)

- [x] `tsc` refresh for text `lib/` + `.d.ts` (2026-12-15): rebuild produces no
  diff against the committed `lib/`; `tsc --noEmit` clean; `test:assets` 157/157,
  `test:punctuation` 7/7, `test:errors` 8/8. Umbrella facade `lib/` regenerates
  from its single re-export and is current. Umbrella version lag (0.3.18 vs
  children 0.3.19) is accepted per `P3-end.md` §8.1 F3; the version checker
  allows per-package versions.
- [x] `npm pack` review at final versions: gate scanner clean for all 11
  packages; text `0.3.19` real tarball 620 files / 25 MB packed, no ORT/QNN/
  NNAPI/fastrpc vendor lib, no test/build/target leak; `lib/index.js` 71,898 B,
  `lib/index.d.ts` 34,046 B, `main` resolves.
- [x] Release gate CI green before tag (see C2).
- [ ] Re-cut the iOS x86_64 simulator half from the same source snapshot and
  refresh `manifest.json` url / sha256 / size — **optional hardening, not a
  blocker**. Re-verified 2026-12-15 through the tunnel: both legacy Release
  assets are HTTP 200, sizes and sha256 match the shipped manifests, and the
  x86_64 slices carry the same pinned upstream versions as the packaged arm64
  slices (ORT 1.28.2, sherpa-onnx 2.0.3); host `lipo -create` merge was
  verified in `P3-end.md` §8.1 F1. A full same-snapshot x86_64 cross-rebuild
  can still be scheduled if the ORT/sherpa source configuration changes.
- Registry state at this check: binary packages, `speech`, `vision`,
  `vision-camera` already published at `0.3.19`; `runtime-ios` at `0.3.18`;
  `@react-native-nitro-onnx/text` is the first-publish package; the umbrella
  `react-native-nitro-onnx` follows its own version line (`0.1.8` on npm,
  `0.3.18` locally).
- Publish order: binary packages (`runtime-*`, `speech-android*`) first, then
  code packages that pin them (`speech`, `text`, `vision`, `vision-camera`).

## C. Open items

### C1. Clean-environment tarball dependency closure — verified 2026-12-15

Fresh `/tmp` project, official registry, `--ignore-scripts`, all 10 published
packages installed together.

- **Versions / manifest**: installed versions match the release pins; installed
  file counts match the dry-run baseline exactly (core 63, runtime-android 13,
  runtime-android-qnn 13, runtime-ios 47, speech 195, speech-android 14,
  speech-android-qnn 8, text 620, vision 1088, vision-camera 150).
- **Android ELF closure**: plain ORT ships arm64-v8a / armeabi-v7a / x86_64 /
  x86; QNN variant ships arm64-v8a only. Every `libonnxruntime.so` and sherpa
  `.so` `DT_NEEDED` is system libs (`libc/libdl/libm/liblog/libandroid`) plus
  `libonnxruntime.so` for sherpa; no direct `NEEDED` on `libQnn*`,
  `libneuralnetworks.so`, `libcdsprpc`/`libhexagon`/`libadsprpc` — those EP
  backends are dlopen'd by string. ELF Class/Machine match each ABI.
- **No duplicate ORT**: `libonnxruntime.so` exists only under `runtime-android`
  (4 ABI) and `runtime-android-qnn` (arm64); speech / text / vision carry no ORT
  `.so`. The sherpa iOS archive (328 members) contains no ORT objects; ORT links
  from `runtime-ios` at app build. Plain and QNN runtime packages are mutually
  exclusive variants; an app links one ORT closure.
- **iOS xcframework**: both `ios-arm64` and `ios-arm64_x86_64-simulator` slices
  carry Headers, `module.modulemap`, `Info.plist` and the binary; device slice
  arm64, simulator slice arm64 (the x86_64 Intel half is restored by the
  runtime-ios / speech `sim-x86_64.cjs` postinstall, see B; both postinstalls
  were skipped in this clean-env run via `--ignore-scripts`). Frameworks are
  unsigned at rest and are re-signed when the host app is built.
- **text**: 620 files; six Rust tokenizer archives (four Android ABIs, iOS
  device arm64, iOS simulator universal `x86_64 arm64`); no dynamic runtime
  leak; `main`/`types` resolve.
- **Notices**: `NOTICE` ships in every package. `vision-camera` has no
  `THIRD_PARTY_LICENSES/` by design — it vendors no third-party source or binary;
  its NOTICE records the Gradle/npm dependency licenses that arrive in the app
  graph.

Still outside this host check (require a real Xcode / Gradle build or device
run, per §9): final app-binary Mach-O load commands and rpaths, framework
signature after host signing, packaged APK `.so` layout and ABI dedupe, and the
simulator x86_64 postinstall lipo merge on a generic destination. The shipped
xcframeworks are iOS-only; there is no macOS arm64 native slice to verify.

### C2. Release / publish pipeline — static gate landed; automated publish still manual

`.github/workflows/release-gate.yml` runs on PR, push to `main`, tag `v*`, and
manual dispatch: `scripts/check-versions.mjs` (exact internal pins, self-
consistent versions), `scripts/check-pack-manifest.mjs` (per-package `npm pack
--dry-run` leak scan), and on a tag `--registry` that every pinned version is
already published. It deliberately does not build native code or run device E2E;
those remain the manual/Release gate per §9.

The tag `--registry` check is a **fatal** gate: it assumes every sibling has
already been published to npm. Publish in the order in section B (binary
packages first, then the code packages that pin them), and only then push the
`v*` tag. Cutting the tag mid-release — before a pinned sibling is on npm —
fails this check by design; do not weaken it to a warning, republish the
missing sibling first.

Automatic `npm publish` is **not** wired and stays manual: this repo has no root
workspace, binary packages must publish before the code packages that pin them,
and no npm token / protected environment is configured. Publish in the order
listed in section B.

### C3. Release deliverables — assembled

`ep-support-matrix.md`, `ep-model-coverage.json`, `ep-test-results/`,
`ep-profiling/`, this file. Evidence originally lived in `dev/P3-end.md` and
scratch logs; pointers are kept in each record.

### C4. Declaration downgrade aligned to evidence — done

README claims match the tiers in `ep-support-matrix.md`: no ANE claim for
CoreML; QNN scope limited to SM8750/v79; NNAPI accelerator execution
`not-verified`; vision device EP baseline `not-verified`; no public claim of
querying excluded providers or fallback node counts.

## D. Deferred (mark `not-verified` / `unsupported`; do not block the CPU release)

- Strict + QNN init-failure path (factory registered, HTP backend init fails) —
  needs a partial-closure real device.
- bert_ner entity-label F1; real audio / real mel task metrics; VAD divergence
  pending real audio and real initial state.
- Long-run stress, thermal throttling, heat observation; NNAPI session memory;
  HTP-resident model context memory.
- Real long-context KV-cache reuse and memory; beam/sampling/long-output memory
  accepted on constant-weight toy graphs only.
- Vision real-model EP baseline (fixtures not on disk, not reproducible here).
- Sherpa prebuilt provenance + SHA256 manifest: commit a generator/record that
  pins each shipped Android `.so` and iOS framework slice (path, arch, size,
  SHA-256) plus build provenance (sherpa-onnx 2.0.4, routing patch commit,
  ORT/QAIRT version), with a gate that recomputes and compares on-disk binaries.
- Real-model integration tests in a dedicated CI job: run the CPU path on a
  periodic schedule (not per-PR), fetching fixtures via the existing download
  script rather than committing weights; QNN/HTP stays reference-device only.
- XNNPACK bytes-construction path availability conclusion backfill.
- Provider observability three-tier report: append state, excluded-providers to
  JS, node-level evidence.
- Rust panic boundary driven by a real exported FFI function (currently a
  standalone `catch_unwind` panic test).
- SM6435 / v73 HTP; other Snapdragon SoCs not on the QAIRT allowlist.

## Packaging conventions recorded

- The repository root carries a MIT `LICENSE`; each package's manifest declares
  `license: MIT` and ships `NOTICE` + `THIRD_PARTY_LICENSES/`. The per-package
  tarball itself does not copy a standalone LICENSE file, matching the
  already-published 0.3.18 packages.
- No large language model or vision model weights ship in any package; the only
  bundled weights are designed-in small assets (silero VAD 208 KiB; text
  dictionaries).
- QAIRT / QNN SDK and HTP backend libraries are never redistributed through npm.
