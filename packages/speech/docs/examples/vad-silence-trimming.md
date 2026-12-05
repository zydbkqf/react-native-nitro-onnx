# Silence trimming example

Part of [`@react-native-nitro-onnx/speech`](../../README.md). One-shot silence removal that keeps the original timeline mapping.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

`trimSilence()` is the one-shot counterpart of the streaming API: hand it a whole
buffer and get the speech back with the silence removed.

```typescript
// Before offline ASR / embedding extraction: drop the dead air.
const { samples, segments } = await vad.trimSilence(pcm, {
  padMs: 120,        // keep a little context around each turn (default 120)
  mergeGapMs: 0,     // keep turns separate (default 0)
  keepAudioWhenSilent: false,
});

await offlineAsr.transcribe(samples);

// `segments` are spans of the ORIGINAL buffer, so results computed on `samples`
// can be mapped back to the untrimmed timeline.
console.log(segments.map((s) => `${s.startMs}-${s.endMs}ms`));
// No per-segment audio here: the bytes live once, in `samples`.
```

It runs on a detector owned privately by this `Vad` object, so it never disturbs
a microphone stream running on the same instance, and repeated calls are
independent of each other. Two caveats: turn boundaries come from the VAD, which
is generous at the tail — `padMs` is a minimum, not an exact crop — and a buffer
shorter than ~0.2 s cannot contain a detectable turn, so the result is empty.
