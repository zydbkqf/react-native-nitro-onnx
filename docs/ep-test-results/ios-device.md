# iOS device — iPhone 17 Pro Max

## Environment

- Device: iPhone 17 Pro Max, iOS 27.2.1, arm64.
- Closure: `cpu` / `coreml` / `xnnpack`.
- Probe: `~/Projects/test/P51Alignment.tsx`, statically packaged
  `main.jsbundle`; dependency fixtures bundled under `.app/dep/` (DEBUG does not
  use Metro).

## Alignment (CPU vs `provider:'coreml'`, same input)

| Task | Fixture | Compared output | Result |
| --- | --- | --- | --- |
| classifier | toy-cls | label / score | negative; score 0.7310585975646973, `rel=0` |
| encoder | toy-encoder | dim / cosine / maxAbs | 1×4; cos=1.000000, maxAbs=0, l2rel=0 |
| reranker | toy-rerank | order / scores | order 0,1; 0.881 / 0.881 |
| matcher | nli-toy | label / bestRef / entailment+contradiction | unrelated; bestRef=1; scores equal |
| grammar | toy-cls | label / score | OK; score equal |
| rewriter | gec-tiny | rewrite text / stop markers | `"She goes to school every day."`; truncated=false, decodeFailed=false |

Overall: `SUMMARY failed=0`.

## Runtime checks

- Lifecycle: encoder, 5 rounds load→infer→unload; `isLoaded()` true after load,
  false after unload.
- Dual session: `Promise.all` concurrent load, inference (count 1/1), unload —
  all pass.
- XNNPACK guard: on iOS `provider:'xnnpack'` does not throw and degrades to CPU
  (label negative, score 0.731…); no separate XNNPACK session is mounted.

## Dependency closure (host-side Mach-O audit of the final `.app`)

- ORT CoreML EP and XNNPACK EP are statically compiled: CoreML append symbol,
  `CoreMLProviderFactory::CreateProvider`, `CoreMLExecutionProvider::Compile`,
  CoreML options; XNNPACK factory / provider and subgraph init symbols present.
- dylib links the system `CoreML.framework`; embedded private frameworks only
  `hermesvm`, `React`, `ReactNativeDependencies`. No standalone onnxruntime /
  xnn / protobuf dynamic library, no third-party ORT dynamic dependency.
- Three `@rpath` frameworks resolve inside `.app/Frameworks`;
  `codesign --deep --strict --verbose=2` passes (valid on disk, satisfies Designated
  Requirement).

## Boundaries not verified

- The JS facade exposes neither `activeProviders()` nor node attribution; CoreML
  takeover node count and the CPU/GPU/ANE tier cannot be reported. Bit-exact
  outputs on toy graphs do not constitute ANE execution evidence.
- RSS / peak memory, CoreML compiled-artifact cleanup after unload, and
  same-session concurrent `Run()` thread safety are `not-verified` on this route.
