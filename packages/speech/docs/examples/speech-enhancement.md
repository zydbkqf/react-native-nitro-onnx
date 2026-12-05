# Speech Enhancement

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Noise suppression (GTCRN / DPDFNet) and VoxLock target-speaker extraction.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

Noise suppression for clean speech output. Three model families are supported via `denoiserType`:

| `denoiserType` | Model | Notes |
|---|---|---|
| `"gtcrn"` (default) | GTCRN (`gtcrn_simple.onnx`) | Lightweight, good quality |
| `"dpdfnet"` | DPDFNet | Supports `attenuationLimitDb` |
| `"voxlock"` | VoxLock (`voxlock_enroll.onnx` + `voxlock_chunk*.onnx`) | Target-speaker extraction, see below |

Both offline (whole-buffer) and streaming (chunked) APIs are available:

```typescript
const enhancer = speech.createSpeechEnhancement();
await enhancer.load({
  modelDir: `${RNFS.DocumentDirectoryPath}/denoiser`,
  model: "gtcrn_simple.onnx",
  denoiserType: "gtcrn",
  numThreads: 2,
});

// Offline
const clean = await enhancer.denoise(noisyPcm);
// clean.samples is an ArrayBuffer of f32 PCM at clean.sampleRate.

// Streaming
const frameShift = enhancer.getFrameShiftInSamples();
let chunk = await enhancer.processChunk(noisyChunk);
if (chunk.samples.byteLength > 0) {
  // emit / accumulate enhanced audio
}
const tail = await enhancer.flush(); // flush + reset for the next utterance
```

> **Note:** `processChunk` may return audio with empty `samples` when not enough input has been accumulated yet. `flush()` also resets the stream so the instance can be reused.

## Target-speaker extraction (VoxLock)

VoxLock keeps one enrolled speaker and suppresses everything else — unlike GTCRN/DPDFNet it is not a plain denoiser, so it takes two model files and an enrollment clip instead of `model`:

```typescript
const extractor = speech.createSpeechEnhancement();
await extractor.load({
  modelDir: `${RNFS.DocumentDirectoryPath}/voxlock`,
  model: "",                      // unused for voxlock
  denoiserType: "voxlock",
  enrollModel: "voxlock_enroll.onnx",
  chunkModel: "voxlock_chunk_int8.onnx",
  voiceSamplePath: `${RNFS.DocumentDirectoryPath}/target_speaker.wav`, // ≥ 3 s
});

const targetOnly = await extractor.denoise(meetingPcm);

// Switch speaker at runtime (applies to the offline denoiser immediately and
// resets the streaming one, so the new clip takes effect on the next chunk):
await extractor.setVoiceSample(otherSpeakerPcm, 16000);
await extractor.setVoiceSampleFile(`${RNFS.DocumentDirectoryPath}/other.wav`);
```

Models: https://github.com/arbazsiddiqui/voxlock/releases/tag/sherpa-onnx-models (`voxlock_enroll.onnx` + one chunk variant; the int8 variants are ~4x smaller).

Behaviour worth knowing:

- When `voiceSamplePath` is omitted, the speaker is taken from the input audio itself — useful for "isolate the loudest talker", but far less reliable than an explicit clip.
- `voxlock` instances are **not** shared through the internal model cache (each one carries per-speaker enrollment state, so sharing would let another instance silently take over the denoiser). Expect one model load per instance and keep a small number alive.
- `attenuationLimitDb` and `numThreads` are ignored by the upstream VoxLock pipeline; `provider` still applies.
- The enrollment clip must be 16 kHz mono; `setVoiceSampleFile` reads the WAV and assumes 16 kHz.
