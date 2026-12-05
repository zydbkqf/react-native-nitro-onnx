# VAD example

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Streaming voice activity detection with a sliding pre-buffer.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

```typescript
const vad = speech.createVad();
await vad.initialize({
  // modelPath is optional; the bundled silero_vad.onnx is used by default.
  threshold: 0.5,
  minSilenceDurationMs: 500,
  minSpeechDurationMs: 250,
  preBufferMs: 300,
});

// Subscribe to events.
vad.onSpeechStart = (segment) => {
  console.log("speech started at", segment.startMs);
};
vad.onSpeechEnd = (segment) => {
  console.log("speech ended at", segment.endMs, "samples", segment.samples);
};

// Feed microphone chunks.
await vad.process(microphoneChunk);

// When the stream ends, flush so the last turn — including audio that does not
// fill a whole VAD window — is emitted instead of being dropped.
const tail = await vad.flush(); // VadSegment[]
```
