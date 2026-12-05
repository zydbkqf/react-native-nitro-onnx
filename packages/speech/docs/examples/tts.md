# TTS example

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Kokoro / VITS / Matcha / Pocket / ZipVoice synthesis, incremental playback and WAV export.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

```typescript
const tts = speech.createTts();
const modelDir = `${RNFS.DocumentDirectoryPath}/kokoro`;
await tts.load({
  type: "kokoro",
  modelDir,
  acousticModel: `${modelDir}/model.onnx`,
  voices: `${modelDir}/voices.bin`,
  tokens: `${modelDir}/tokens.txt`,
  lexicon: `${modelDir}/lexicon.txt`,
  numThreads: 4,
  outputSampleRate: 16000,
  speed: 1.0, // default speed
});

// Synthesize with optional per-call speed override
const audio = await tts.synthesize("Hello, this is a test.", 0.9);

// Incremental playback: the callback fires once per generated batch with
// freshly produced samples, so playback can start before synthesis finishes.
tts.onAudioChunk = (chunk) => {
  // chunk.samples is f32 PCM at the MODEL sample rate (not audio.sampleRate,
  // which already went through outputSampleRate), chunk.progress is 0..1.
  enqueue(chunk.samples);
};
const streamed = await tts.synthesize("A longer paragraph to read aloud.");

// Per-generation overrides (all optional; omitted fields keep sherpa defaults):
//   silenceScale  — pause length between sentences (default 0.2)
//   numSteps      — flow-matching steps for ZipVoice / Pocket style models (default 5)
//   extra         — model-specific JSON string, e.g. '{"seed":42,"lang":"en"}'
const tuned = await tts.synthesize("Hello, this is a test.", 1.0, undefined, {
  silenceScale: 0.5,
  numSteps: 8,
  extra: '{"seed":42}',
});
// audio.samples is an ArrayBuffer of f32 PCM at audio.sampleRate.

// Zero-shot voice cloning (Pocket / ZipVoice): pass a reference prompt
// const cloned = await tts.synthesize("Hello, I am Alice.", 1.0, {
//   samples: promptPcm,          // mono f32 PCM of the reference voice
//   text: "Hello, I am Alice.",  // transcript of promptPcm — required by ZipVoice
// });

// Save to WAV file
await tts.saveWav(audio, "/path/to/output.wav");

// External G2P: sherpa-onnx >= 2.0 no longer phonemizes with espeak-ng, so a
// lexicon-only model needs pre-phonemized input. Each array is one sentence;
// values are the Unicode codepoints of the phoneme characters (the `text`
// argument is ignored on this path).
// const audio2 = await tts.synthesizePhonemes([[104, 101, 108, 108, 111]], 0.9);
```

> **Note:** `onAudioChunk` fires on the inference thread while the `synthesize*` promise is still pending; the callback receives chunks at the model sample rate, while the resolved audio has been resampled to `outputSampleRate`. Keep the handler cheap (copy and hand off) and leave it unset when incremental output is not needed.

> **Important:** The synthesized audio is **f32le PCM** (32-bit float, little-endian). When playing with `react-native-audio-api`, you must specify the correct `sampleRate` when creating the `AudioContext`:
>
> ```typescript
> import { AudioContext } from "react-native-audio-api";
>
> const audio = await tts.synthesize("Hello");
> const ctx = new AudioContext({ sampleRate: audio.sampleRate });
> const buffer = ctx.createBuffer(1, audio.samples.byteLength / 4, audio.sampleRate);
> buffer.copyToChannel(new Float32Array(audio.samples), 0);
> const source = ctx.createBufferSource();
> source.buffer = buffer;
> source.connect(ctx.destination);
> source.start();
> ```
