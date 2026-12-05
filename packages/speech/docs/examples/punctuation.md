# Punctuation and ITN

Part of [`@react-native-nitro-onnx/speech`](../../README.md). Restore punctuation and case, and apply FST-based inverse text normalization.

[Model file requirements](../../README.md#model-file-requirements) · [Installation](../../README.md#installation)

Two separate post-processing features over recognized text.

## Punctuation restoration

Backed by sherpa-onnx's punctuation C API. One `Punctuation` instance can hold
either or both models:

| Model | Config field | Method | Languages |
|---|---|---|---|
| Offline CT-Transformer | `ctTransformer` | `addPunct(text)` | Chinese + English |
| Online CNN-BiLSTM | `cnnBilstm` + `bpeVocab` | `addPunctChunk(text)` | English |

`addPunct` is whole-text: pass the full unpunctuated string. `addPunctChunk` is
for streaming: pass one text fragment at a time and concatenate the results —
the CNN-BiLSTM processes each fragment independently. Each method rejects when
its backing model was not configured.

### Model files

```
punct/
  model.onnx                      # sherpa-onnx-punct-ct-transformer-zh-en-vocab272727-2024-04-12
  model.int8.onnx                 # sherpa-onnx-online-punct-en-2024-08-06
  bpe.vocab                       # required alongside cnnBilstm
```

Both are available from the
[`punctuation-models`](https://github.com/k2-fsa/sherpa-onnx/releases/tag/punctuation-models)
release.

### Example

```typescript
const punct = speech.createPunctuation();
await punct.load({
  modelDir: `${RNFS.DocumentDirectoryPath}/punct`,
  ctTransformer: "model.onnx",
  cnnBilstm: "model.int8.onnx",
  bpeVocab: "bpe.vocab",
  numThreads: 2,
});

console.log(punct.isOfflineLoaded(), punct.isOnlineLoaded());

// Offline: whole text
console.log(await punct.addPunct("how are you i am fine"));
// -> "how are you? i am fine."

// Online: one streaming fragment at a time
console.log(await punct.addPunctChunk("how are you"));
// -> "how are you?"
```

## Inverse text normalization (ITN)

sherpa-onnx has no standalone ITN C API — ITN is applied through **rule FSTs**
(`rule_fsts` / `rule_fars`), which are loaded into the recognizer and rewrite
the output text before it is returned (e.g. `"一二三"` → `"123"`). The same
fields on `TtsModelConfig` do the reverse (text normalization) on TTS input.

Set them on `AsrModelConfig` (offline and streaming) or `TtsModelConfig`:

```typescript
const asr = speech.createOfflineAsr();
await asr.load({
  type: "sense_voice",
  modelDir: `${RNFS.DocumentDirectoryPath}/sense-voice`,
  tokensPath: "tokens.txt",
  model: "model.int8.onnx",
  useItn: true, // SenseVoice's built-in ITN
  ruleFsts: "number.fst, date.fst", // FST-based ITN
  ruleFars: "rules.far", // optional FAR archives
});

const result = await asr.recognize(samples);
```

Comma-separated lists are supported. Each entry is resolved against `modelDir`
unless absolute. Leave both fields unset (the default) to disable ITN.

Rule FSTs come from the FST archives bundled with TTS model releases, e.g.
[`vits-zh-hf-fanchen-C`](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models)
ships `date.fst`, `phone.fst`, `number.fst`, `new_heteronym.fst`.

> **Note:** `useItn` and `ruleFsts` are independent. `useItn` only affects
> SenseVoice (and is on by default); `ruleFsts`/`ruleFars` apply FST rules to
> the final text regardless of model type.
