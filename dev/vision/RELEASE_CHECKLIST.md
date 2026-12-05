# Release Checklist — `@react-native-nitro-onnx/vision`

This is the gate before tagging `vision` at its release version. It consolidates
the P6-D packaging audit and the P6-E validation matrix. No CI automation is wired
in this phase; each item below is a manual check a release owner signs off on.

Reference: [API.md](../../packages/vision/docs/API.md) · [API_COMPATIBILITY.md](../../packages/vision/docs/API_COMPATIBILITY.md) ·
[ARCHITECTURE.md](../../packages/vision/docs/ARCHITECTURE.md) · [scope contract](./p6-scope.md)

---

## Part 1 — Packaging audit (P6-D)

### 1.1 Tarball snapshot after this pass

`npm pack --dry-run` (macOS, `lib` rebuilt with `tsc`) reports **1117 files**,
dominated by the vendored codec sources:

| Entry | Size | Status |
| --- | --- | --- |
| `thirdparty` | 13.8 MB | Vendored JPEG/PNG/WebP codec sources; licenses under `THIRD_PARTY_LICENSES/` |
| `cpp` | 0.58 MB | Real source; `tests` and `bench` excluded |
| `nitrogen` | 0.30 MB | Generated glue; keep |
| `include`, `src`, `lib` | present | Keep |
| `android/build`, `android/.cxx` | 0 bytes | Excluded (local build trees) |
| `cpp/bench` | 0 files | Excluded |
| `docs/` | 0 files | Deliberately not packed; README links point to GitHub blob URLs |

### 1.2 Resolved in this pass

- [x] **D1 — Android build trees excluded.** `files` adds `!android/build` and
      `!android/.cxx`; dry-run confirms only `build.gradle`, `CMakeLists.txt`,
      `consumer-rules.pro`, `gradle.properties`, `AndroidManifest.xml`, the
      Kotlin/Java sources and `cpp-adapter.cpp` ship under `android/`.
- [x] **D2 — `lib` built and tracked.** Removed `/packages/vision/lib/` from
      `.gitignore`; `npm run build` (`tsc`) regenerates `lib/index.js` and
      `lib/index.d.ts`. The packed declaration's export list matches
      `src/index.ts` (embedder/face family and the error exports all present).
      Release flow must still run the build before packing; no `prepare`
      script was added, matching the other packages' convention.
- [x] **D3 — Docs stay out of the tarball.** `docs/` is not in `files`; README
      internal links were switched to GitHub `blob/main` URLs, and a Documentation
      section indexes the API, examples and guides there.
- [x] **D4 — Bench sources excluded.** `!cpp/bench` added to `files`.
- [x] **D5 — `manifest.json` added.** Mirrors the core/runtime manifest schema:
      package name, ORT version, platforms/ABIs, minimum iOS/Android versions and
      C++ standard; listed in `files`.
- [x] **D6 — SPM limitation documented.** The install guide states the
      `Package.swift` `core` dependency is a local path for the monorepo layout;
      standalone SwiftPM resolution is unsupported, CocoaPods is the iOS path.
- [x] **D7 — Vendored codecs licensed.** libjpeg-turbo 3.2.1 (IJG + BSD-3),
      libpng 1.6.59 (libpng-2.0), libwebp 1.6.0 (BSD-3 + PATENTS) have license
      copies under `THIRD_PARTY_LICENSES/`; a `NOTICE` summarizing them and the
      nitro-modules MIT binding ships with the package.

### 1.3 Remaining manual verification before publish

- [ ] **D8 — Exports, types and peer ranges.**
      - The `.` export resolves `types` → `lib/index.d.ts`, `default` →
        `lib/index.js`; verify a consumer TypeScript project resolves types
        without `any` leakage.
      - `peerDependencies`: `react` `*`, `react-native` `>=0.78.0`,
        `react-native-nitro-modules` `>=0.35.8`. Confirm these minimums match
        what was actually built and tested; tighten if a lower RN version has
        never run.
      - Shipped `dependencies`: `core`, `runtime-android`, `runtime-ios` pinned
        to the exact vision version. Verify no other ORT/vision transitive dep
        slips in.
- [ ] **D9 — Dependency closure from one install.** A consumer installs only
      `@react-native-nitro-onnx/vision`; they must not need to name or install
      `core` / `runtime-android` / `runtime-ios` by hand. Confirm the closure
      resolves on a clean `npm install` in a new template.
- [ ] **D10 — Release artifacts per platform.**
      - Android: `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` all present in the
        release APK/AAB; `arm64-v8a` carries the NNAPI/XNNPACK-capable ORT build
        unless QNN is substituted.
      - iOS: device (`arm64`) and simulator slices both build; minimum iOS 15.0.
      - Confirm no debug-only symbols, test fixtures or oracle images are
        referenced by the release target.

### 1.4 Packaging verification commands

```sh
# From packages/vision
npm run build                      # regenerate lib
npm pack --dry-run --json | node -e '
  const d=JSON.parse(require("fs").readFileSync(0));
  const f=d[0].files;
  const top={};
  for (const x of f) top[x.path.split("/")[0]]=(top[x.path.split("/")[0]]||0)+x.size;
  console.log(top);
'
# Expect: android/build and android/.cxx = 0; thirdparty only codec sources;
# lib/ present and non-empty; docs decision applied.
```

---

## Part 2 — Release validation matrix (P6-E)

Run every applicable cell before tagging. CPU inference is the guaranteed path;
optional EP cells are run only on devices/builds that support the EP.

### 2.1 Platform × build × install matrix

| # | Platform | Build | Install | Provider | Result |
| --- | --- | --- | --- | --- | --- |
| E1 | Android real device (arm64) | Debug | Fresh | CPU | ✅ PASS — 2607DRA18C, RESULT OK |
| E2 | Android real device (arm64) | Release | Fresh | CPU | ☐ |
| E3 | Android real device (arm64) | Release | Upgrade (previous version → this) | CPU | ☐ |
| E4 | Android emulator (x86_64) | Debug | Fresh | CPU | ☐ |
| E5 | Android emulator (x86_64) | Release | Fresh | CPU | ☐ |
| E6 | Android real device (arm64) | Release | Fresh | Optional EP (NNAPI / XNNPACK) | ☐ |
| E7 | Android Qualcomm device, QNN installed | Release | Fresh | QNN + CPU fallback | ☐ |
| E8 | iOS real device (arm64) | Debug | Fresh | CPU | ☐ |
| E9 | iOS real device (arm64) | Release | Fresh | CPU | ☐ |
| E10 | iOS real device (arm64) | Release | Upgrade | CPU | ☐ |
| E11 | iOS simulator (x86_64 / arm64) | Debug | Fresh | CPU | ✅ PASS — iPhone Duo (iOS 27.1, arm64), RESULT OK |
| E12 | iOS simulator | Release | Fresh | CPU | ☐ |
| E13 | iOS real device | Release | Fresh | Optional EP (CoreML where supported) | ☐ |

Notes:

- E7 requires the opt-in `runtime-android-qnn` package and `QNN_ROOT`; it is not
  part of the default install. QNN results are a compatibility check, not a
  numerical certification (see `p5-evidence.md`).
- Upgrade installs carry the previous app's cached models; confirm a reload swaps
  the session cleanly and no stale handle persists.
- A clean-install cell must reach a first inference without the consumer naming
  any internal package.

### 2.1a Device validation run — 2026-12-04 (Debug / CPU)

Host: standalone consumer app `VisionConsumer` (RN 0.88.1, react 19.3.1,
`react-native-nitro-modules` 0.37.2) depending on the local vision source via
`file:`. Xcode 27.2, NDK 27.1.12297006, ORT from the runtime prebuilts.

- **E11 — iOS simulator (arm64, iPhone Duo, iOS 27.1, Debug, CPU):**
  `RESULT OK`. Full E2E script reached its terminal assertion.
- **E1 — Android real device (2607DRA18C, arm64, Debug, CPU):**
  `RESULT OK`. Gradle's ddmlib install hit `INSTALL_FAILED_USER_RESTRICTED`
  (device USB-install restriction); a direct `adb install -r -g` succeeded and
  the on-device E2E finished green.

Task families exercised on both: YOLO v8n / v10n / 11n detection, v8-seg
segmentation, PP-OCRv5 + RapidOCR PP-OCRv4 detection/classify/recognize, 180° rotated OCR,
Quad + `createQuadFromBox` boundary validation, document quad / rectify /
mask, DocTR DB, BlazeFace landmarks, generic embedder, face recognizer
cosine separation, MoveNet pose, segmenter unload, load-after-unload rejection,
concurrent-load supersede, bad reload keeping the prior model, and `VisionError`
code mapping. Reported separations: embedder same 0.992 / different 0.102,
recognizer same 0.992 / different 0.251 (Android; iOS 0.987/0.110 and
0.982/0.290).

**Packaging / binding defects caught by this run and fixed:**

1. `cpp/FrameInfo.cpp` was missing from the iOS podspec source list and the
   Android `CMakeLists.txt`; the macOS CMake target had it, so native tests
   passed while both consumer builds linked without `orientFrame` /
   `framePreprocessOptions`. Added to both source lists.
2. `core/cpp/session/SerializedSession.cpp` was missing from the Android
   `CMakeLists.txt`; iOS core podspec globs `cpp/session/*.cpp` so it picked it
   up, Android's explicit list did not. Added; restores `serializedSession`.
3. The JS `wrapHybrid` helper wrapped each Nitro hybrid in a `Proxy`. A Proxy
   hides the JSI `NativeState`, so native property getters failed with
   "this does not have a NativeState" and hybrids passed back to native failed
   conversion. Replaced the Proxy with in-place method shadowing on the native
   object itself; object identity and `NativeState` are preserved, and async
   rejections are still mapped to `VisionError`.
4. `package.json` `exports["."]` targets (`lib/index.js`, `lib/index.d.ts`)
   lacked the leading `./`, which Metro rejected and fell back past the export
   map. Fixed to `./lib/...`.

**Environment-only gaps (not code defects):** the fixture server was missing
13 bus-variant images (EXIF-rotated, alpha, HEIC, WebP, padded / stored).
Those decode branches recorded a per-step `FAIL` but did not abort the run;
the core `bus.jpg` path and every model task passed.

Still open: E2–E10, E12, E13 (release builds, emulator, upgrade installs,
device builds, optional EP), and the 2.3 performance / memory regressions.

### 2.1b Fresh-template closure run — 2026-12-04 (Debug)

Host: a standalone fresh RN 0.88.1 template (`FreshVision`, react 19.3.0,
`react-native-nitro-modules` 0.37.2, npm) depending on the four local packages
through `file:`. Local `file:` deps are symlinks that Metro does not resolve
outside the app root, so the closure was installed as real directory copies
for this run; a registry tarball install copies files the same way and does
not reproduce the symlink limitation.

- **D8 — Type resolution:** `tsc --noEmit` exits 0 against the installed
  packages; package types resolve `lib/index.d.ts` → `lib/specs/OnnxVision.nitro.d.ts`
  with no `any` leakage from the vision package. The only initial complaints
  were implicit-any annotations in the test app's own script, fixed there.
- **E1 — Android real device (SM6435 / iolite, 2607DRA18C, arm64, Android 16,
  Debug):** four-ABI debug APK (`arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`)
  built and installed via `adb install -r -g`; on-device E2E `RESULT OK`.
- **Android optional EP probe (Debug, same device):** `nnapi` and `xnnpack`
  sessions both returned `ready` with 5 detections; no crash. The JS surface
  does not expose active providers, so this confirms session creation and
  inference with the requested EP, not which operators were partitioned onto it.
- **E11 — iOS simulator (arm64, iPhone Duo, iOS 27.1, Debug):** CocoaPods
  resolved the four-package closure (`NitroOnnxVision` → `RNNitroOnnxCore` →
  `RNNitroOnnxRuntimeIos`) from the installed packages; `BUILD SUCCEEDED` and
  the simulator E2E `RESULT OK`. ORT xcframework slices: simulator
  `x86_64 + arm64`, device `arm64`.

**Packaging / binding defect caught and fixed in this run:**

5. The forked NNAPI factory header declared the standalone legacy extern with
   `ORT_API2_STATUS`, which expands to a function-pointer type rather than a
   function declaration. The call went through a zero GOT slot and faulted at
   `pc 0x0` when `provider: "nnapi"` was requested. The legacy factory symbol
   is also only exported in the arm64 ORT prebuilt, so the other ABIs failed at
   link time with an undefined symbol. NNAPI is now appended through the generic
   name-based C API (`SessionOptionsAppendExecutionProvider("Nnapi", ...)`)
   like XNNPACK; the unused legacy factory header was removed. A missing or
   unsupported backend still downgrades to CPU through the fallback loop.

Still open from this run: E2/E3/E6/E7/E8/E9/E10/E12/E13 (release builds,
emulator, upgrade installs, iOS device, QNN), registry tarball single-package
resolution (the three sibling packages are not published yet), the core-common
npm assembly, and the 2.3 performance / memory regressions.

### 2.2 Example end-to-end matrix

Each public example runs once on the target platform (at minimum E2 Android
release and E9 iOS release), with a lawfully licensed or caller-supplied model.

| # | Example | Load | Input | Result check |
| --- | --- | --- | --- | --- |
| X1 | [YOLO detection](../../packages/vision/docs/examples/01-yolo-detection.md) | `loadFromFile` | file / decoded `Image` | Boxes in source pixels; label from `labels` |
| X2 | [Segmentation](../../packages/vision/docs/examples/02-image-segmentation.md) | `loadFromFile` | decoded `Image` | Box + cropped mask; mask scale mapping correct |
| X3 | [PaddleOCR](../../packages/vision/docs/examples/03-paddleocr.md) | recognizer + optional classifier | shared decoded `Image`, detector regions | Text, score, box, `rotation` |
| X4 | [Document processing](../../packages/vision/docs/examples/04-document-processing.md) | `document-quad` | decoded `Image` | Quad produced; `rectifyDocument` returns flat image |
| X5 | [Face recognition](../../packages/vision/docs/examples/05-face-recognition.md) | detector + recognizer | decoded `Image`, landmarks/box | Embeddings returned; cosine computed in JS |
| X6 | [Generic embedding](../../packages/vision/docs/examples/06-generic-image-embedding.md) | `loadFromFile` | single + batch images | Vector length matches `dimensions`; batch order preserved |
| X7 | [MoveNet pose](../../packages/vision/docs/examples/07-movenet-pose.md) | `movenet` | decoded `Image` | 17 joints with name/score/coordinates |

Cross-checks for every example:

- `state` transitions `idle → loading → ready`; a failed load keeps the previous
  model when one was serving.
- Rejections surface as `VisionError` with one of the six frozen codes (or a
  plain `Error` for an out-of-contract failure); verify the code in the rejection
  matches the documented cause.
- `unload()` after the screen closes releases the session; a later call before
  reload rejects cleanly.
- No model weights are bundled in the sample; every model is caller-provided and
  license-cleared.

### 2.3 Performance and memory regression

- [ ] **Baseline latency.** Record per-example mean/median inference time on the
      E2 and E9 release builds against the previous release; flag a regression
      outside the recorded noise band. These are release gates, not published
      numbers.
- [ ] **Memory after load.** Measure retained native memory after loading a
      session and running a batch; compare to baseline.
- [ ] **Unload / reload cycles.** Repeat load → inference → `unload` N times;
      native memory should return to the pre-load level (no session/plan/pixel
      buffer retained).
- [ ] **Batch memory.** For X6 batch, confirm memory scales with `maxBatchSize`
      and drops after the call; no per-chunk buffer leaks.
- [ ] **Frame-loop behavior.** Sustained decode → inference → release on a
      camera/frame loop: no growth over a fixed window; callers own drop-frame /
      throttle, the session serializes one `run()` in flight.
- [ ] **Error-path cleanup.** Force a decode failure and a provider-unavailable
      path; verify no half-initialized session or scratch buffer leaks.

### 2.4 Known risk to exercise explicitly

- [ ] **Routed hybrid on the real bridge.** The JS entry shadows methods on each
      native hybrid object in place (no Proxy, so `NativeState` and object
      identity are preserved) so async rejections carry the `VisionError` code.
      macOS native tests cover the C++ path but not the RN bridge; at least one
      E2 install (E2 or E9) must exercise a successful load/inference and a
      forced rejection on a real device/simulator to confirm the wrapper and the
      wire prefix round-trip work over the bridge.

---

## Part 3 — Pre-tag sign-off

- [ ] Public surface matches `API.md`; no undocumented export, no removed stable
      member (per `API_COMPATIBILITY.md`).
- [ ] `lib` rebuilt and export list matches `src/index.ts`.
- [ ] Tarball size and file list reviewed per 1.1; D1–D3 resolved.
- [ ] All blocking matrix cells (E1, E2, E4, E5, E8, E9, E11, E12) pass.
- [ ] All seven examples run end to end on at least one Android release and one
      iOS release build.
- [ ] Memory and latency regression compared to baseline; no unaddressed leak.
- [ ] Version bumped per the project convention (patch = package-count increment);
      companion `core` / `runtime-android` / `runtime-ios` share the exact
      version.
- [ ] Release CI / native build is green before the tag (extension rule from the
      project: do not tag until the release build has passed).
