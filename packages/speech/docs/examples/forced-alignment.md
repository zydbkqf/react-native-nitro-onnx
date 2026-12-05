# Forced alignment example

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Word-level timestamps for a known transcript (MFA TextGrid).

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

```typescript
const aligner = speech.createForcedAligner();
await aligner.load({ modelDir: mfaDir, lexicon: "lexicon.txt" });

const result = await aligner.align(pcm, "the quick brown fox jumps over the lazy dog");

const words = result.tiers.find((t) => t.name === "words");
for (const w of words?.intervals ?? []) {
  if (w.text) console.log(`${w.text}: ${w.startSec.toFixed(2)}-${w.endSec.toFixed(2)} s`);
}
// result.textgrid is a Praat TextGrid document you can save as .TextGrid.
```
