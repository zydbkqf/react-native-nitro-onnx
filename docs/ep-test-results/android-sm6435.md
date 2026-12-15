# Android — SM6435 (`8be8d9`)

## Environment

- Device: iolite / parrot, model `2607DRA18C`, SoC reported `SM6435`; QNN
  router enumerates `SM6450Q` (`QNN_SOC_MODEL_SM6450Q=65`). arm64-v8a,
  Android 16 / SDK 36, qcom.
- Vendor ships QNN 2.33.0 with v73 stub/skel; Hexagon architecture is v73.
- Plain CPU closure; QNN HTP on this machine is `not-verified / unsupported`.

## Results

| Check | Result | Evidence |
| --- | --- | --- |
| Three core test binaries | exit 0; same-session probe 20 ok / 0 errors | `P3-end.md` §13.5 |
| Rust tokenizer round-trip (scratch RN host `com.test`) | 413 PASS, 0 real FAIL; encode/decode round-trip verbatim, no tombstone / SIGSEGV / FATAL | `P3-end.md` §13.9 |
| XNNPACK bert_ner crash symbolization | Reproduced on the local unstripped relink; frames symbolized to the XNNPACK fp32 Softmax rmax ukernel chain | `P3-end.md` §6.3 |

## QNN HTP attempt — unsupported on this SoC

Three closure probes plus a scratch ORT rebuild against the 2.33 headers:

| Closure | Result |
| --- | --- |
| QAIRT 2.40 + v73 stub/skel | Backend loads, but router rejects `SM6450Q`: `Unsupported SnapdragonModel`, init router fails, all nodes fall back to CPU |
| QAIRT 2.33 + v73 stub/skel | ORT prebuilt (QNN API baseline 2.30) rejects: no valid interface for `libQnnHtp.so` |
| 2.40 + explicit `soc_model=65` | Router still detects SM6450Q and rejects; explicit override does not bypass the backend SoC allowlist |
| ORT rebuilt against 2.33 headers (scratch only, not shipped) | Interface 2.25.0 negotiates, backend loads, but router reports `SoC model unknown / Unable to load Remote symbols 4000`, setup backend fails, all nodes CPU |

Conclusion: under ORT 1.28.2 and the two SDK sets available, no usable HTP session
is established on this device. Possible unlock paths (newer QAIRT with SM6450Q in
the HTP allowlist; FastRPC channel / remote-symbol load diagnosis) were not
pursued. HTP evidence remains the SM8750 / v79 record; this machine is marked
`not-verified / unsupported` and does not block the CPU release.

## Boundaries

- Text encode/decode success path only; FFI rejection paths are covered by host
  Rust 8/8 and host text 52/52, not reachable from JS here.
- v75 alternate stub/skel not verified on this device.
