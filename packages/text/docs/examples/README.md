# Examples

Each example walks one task from model load to result. All use the same entry:

```ts
import { getOnnxText } from "@react-native-nitro-onnx/text";
const text = getOnnxText();
```

| # | Example | Covers |
| --- | --- | --- |
| 1 | [Tokenizer](./01-tokenizer.md) | `encode` / `decode` / `segment`, UTF-16 offsets, ids entry points |
| 2 | [Embeddings, classification and NER](./02-embeddings-and-classification.md) | Encoder similarity, classifier, NER extraction |
| 3 | [Language detection](./03-language-detection.md) | Document `detect()`, per-sentence `detectSentences()` |
| 4 | [Spelling and completion](./04-spelling-and-completion.md) | Hunspell spell checker, CJK spell, completer |
| 5 | [Semantic matcher](./05-semantic-matcher.md) | NLI cross-encoder match against references |
| 6 | [Inflector](./06-inflector.md) | `analyze` / `generate` / `paradigm` |
| 7 | [Rewriter](./07-rewriter.md) | Fixed seq2seq GEC encoder-decoder pair |
| 8 | [Summarizer](./08-summarizer.md) | TextRank extractive summarization |

## Shared conventions

- Model weights, the fastText LID model and completion word lists are **not**
  bundled. Place licensed models in the app bundle, a documents directory, or
  download them at runtime; confirm each model's license before distribution.
- `load()` and inference run off the JS thread and return `Promise`; state and
  index reads (`isLoaded()`, `indexInfo()`) are synchronous.
- Every object exposes `load()` / `isLoaded()` / `unload()`; release a session
  with `unload()` when the screen closes or the model is swapped.
- Reuse one loaded object across calls rather than reloading per request.
- Errors surface as `TextError` with a `code`; see the [Errors section](../../README.md#errors).
- `ModelPath.base` accepts `absolute` / `resource` / `bundle` / `asset`. On iOS
  `resource` / `bundle` resolve to real paths; on Android `asset` is read out and
  copied into the app cache once.

## Training guide

- [Train an intent / text classifier](../guide-training-classifier.md) — fine-tune a Transformers classifier and export ONNX + tokenizer to match the runtime contract.

## Guides in the README

- [Components and capability report](../../README.md#components)
- [Installation](../../README.md#installation)
- [Runtime data and bundled assets](../../README.md#runtime-data)
- [Tokenizer compile flag](../../README.md#tokenizer-compile-flag)
- [One artifact, one file](../../README.md#one-artifact-one-file--or-a-path-if-nothing-hashes-it)
