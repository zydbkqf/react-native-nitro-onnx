# Audio Tagging (environmental sound classification)

Part of [`@react-native-nitro-onnx/speech`](../../README.md). AudioSet sound-event classification to gate ASR or route files.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

Classifies a whole recording into AudioSet labels such as `Speech`, `Music`,
`Dog bark`, `White noise`. Useful for gating ASR ("is there speech at all?"),
routing files in a batch pipeline, or building sound-event triggers.

Two model families are supported; configure exactly one per instance:

| Model | File | Size | Recommendation |
|---|---|---|---|
| Zipformer | `model.int8.onnx` | 26 MB | **Recommended baseline** for mobile and resource-constrained devices; top-1 is near-identical to fp32. |
| Zipformer | `model.onnx` | 88 MB | Only if int8 visibly misranks on your audio and you can afford the memory. |
| CED | `model.onnx` | 28 MB (`ced-tiny`) – 390 MB (`ced-base`) | Optional, for devices with plenty of RAM. Transformer tagger: better multi-label / long-tail mAP, much slower to load and heavier in activations. |

Both need the `class_labels_indices.csv` that ships with the model — the label
names come from it, not from the ONNX graph.

Start with the Zipformer `int8` model: 26 MB is just the weight file, but it also
keeps the ONNX Runtime session, activation buffers and thread pool small enough
to be reasonable on low-end devices — the full fp32 and CED variants are not.

CED's advantage is multi-label / long-tail **mAP**, not top-1 on a single 1–10 s
clip, where the two families usually agree. That ranking comes from the model
families' published audio-tagging results in
[sherpa-onnx `audio-tagging-models`](https://github.com/k2-fsa/sherpa-onnx/releases/tag/audio-tagging-models)
and the CED paper, not from measurements on a phone in this project.

If the question is only "does this clip contain speech at all?", use the bundled
**Silero VAD** instead: it is a dedicated, far cheaper voice-activity detector,
whereas audio tagging is coarse AudioSet event classification (`Speech`, `Music`,
`Dog bark`, `Vehicle`, …) and answers "what sounds are in here" rather than "is
anyone talking".

Keep in mind that the tagger is cached per model path, so loading a Zipformer and
a CED instance in the same app keeps two ONNX sessions (and two weight sets)
resident at once — on Android a 390 MB `ced-base` costs seconds to tens of
seconds on the first load.

```ts
import { getOnnxSpeech } from '@react-native-nitro-onnx/speech';

const speech = getOnnxSpeech();
const tagger = speech.createAudioTagging();
await tagger.load({
  modelDir: modelsDir,                       // contains the model files
  zipformerModel: 'model.int8.onnx',         // or cedModel: 'model.onnx'
  labelsPath: 'class_labels_indices.csv',
  topK: 5,
});

// 16 kHz mono f32 PCM as a Float32Array-backed ArrayBuffer
const labels = await tagger.tag(pcm, 5);
// [{ name: 'Speech', index: 0, prob: 0.983 }, { name: 'Male speech...', ... }]

// Or let native decode a WAV file for you
const fromFile = await tagger.tagFile(wavPath, 1);
```

Behavior notes:

- Use `cedModel` instead of `zipformerModel` to pick the CED family. Setting
  both (or neither) is rejected at `load()`.
- Input must be 16 kHz mono float PCM. `tagFile` accepts WAV; resample to 16 kHz
  yourself for other formats / sample rates.
- Results are ordered by descending probability. Omitting `topK` uses the
  configured default; `-1` returns every label (`0` and every other value below 1
  is rejected), and `topK` above the model's class count is clamped by upstream.
- The tagger is cached by model signature, so several instances that load the
  same model share one ONNX session.
- `tag` rejects an empty buffer instead of returning an empty array.
- `int8` and `fp32` models give near-identical top-1 labels; pick `int8` for
  mobile. `numThreads` above 2 rarely pays off for a single 1–10 s clip.
