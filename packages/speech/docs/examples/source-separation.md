# Source Separation (music stems)

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Split music into stems with Spleeter or a UVR / MDX-Net model.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

Splits a mixed recording into stems: vocals + accompaniment (Spleeter 2-stems)
or a UVR / MDX-Net model (usually `instrumental` + `vocals`).

| Model family | Files | Size | Notes |
|---|---|---|---|
| Spleeter 2-stems | `vocals.fp16.onnx` + `accompaniment.fp16.onnx` | 35 MB | Mask-based, fast, sum of stems reconstructs the mix. `int8` variant also exists. |
| UVR (MDX-Net) | single `.onnx` (e.g. `UVR-MDX-NET-Inst_HQ_3.onnx`) | 30–67 MB | Higher quality on music, slower per minute of audio. |

```ts
import { getOnnxSpeech } from '@react-native-nitro-onnx/speech';

const speech = getOnnxSpeech();
const separator = speech.createSourceSeparation();
await separator.load({
  modelDir: modelsDir,
  spleeterVocals: 'vocals.fp16.onnx',
  spleeterAccompaniment: 'accompaniment.fp16.onnx',
});

separator.outputSampleRate; // 44100
separator.numStems;         // 2

// one ArrayBuffer of f32 PCM per input channel, all the same length
const result = await separator.separate([leftCh, rightCh], 44100);
result.stems[0]; // vocals
result.stems[1]; // accompaniment
```

Behavior notes:

- Pass `uvrModel` as an alternative to the Spleeter pair. Setting both families
  (or only half of the Spleeter pair) is rejected instead of silently picking
  one.
- Both model families run at 44.1 kHz; feeding 16 kHz or 48 kHz audio works
  because upstream resamples it, but you lose bandwidth — upsample with real
  care for high-fidelity offline jobs.
- Configuration is stereo-aware: `stems[i].channels` has the same channel count
  as the input, each buffer `numSamples` floats long. Spleeter keeps stereo
  separation; feeding mono works but loses stereo cues.
- All channels must have the same length; a mismatch throws before reaching the
  model. Buffers are copied on the JS thread, so very long files cost memory —
  chunk long recordings yourself (and cross-fade at the seams).
- The engine is cached by model signature; `numStems`/`outputSampleRate` are
  read after `load()` and throw before it.
