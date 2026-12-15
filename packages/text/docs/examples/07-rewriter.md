# Rewriter

Part of [`@react-native-nitro-onnx/text`](../../README.md).
`createRewriter()` runs one fixed seq2seq task — sentence rewriting, the shape a
GEC model needs — through an encoder-decoder pair. It is **not** a text generator:
there is no `generate(prompt)`, no sampling, no temperature and no top-k. The
caller passes a sentence, not a prompt.

There are **no plans to support autoregressive LLMs** in this package: no
chat-completion API, no prompt-based free-form generation, no beam/sampling
decoder beyond this fixed rewriter, and no retained multi-turn KV-cache. The
encoder-decoder path exists for this single task; larger generative models are
out of scope.

```ts
const rewriter = text.createRewriter();
await rewriter.load({
  encoder: { path: '/models/gec-t5-small/encoder.onnx', base: 'ABSOLUTE' },
  decoder: { path: '/models/gec-t5-small/decoder.onnx', base: 'ABSOLUTE' },
  tokenizer: { path: '/models/gec-t5-small/tokenizer.json', base: 'ABSOLUTE' },
  // From the model catalog. None of these has a default: `decoderStart: 0` is
  // correct for T5 and wrong for models that start from a bos id.
  specialTokens: { decoderStart: 0, eos: 1, pad: 0 },
  vocabSize: 32128,
  maxLength: 128,
  maxNewTokens: 32,
  // No prefix: a GEC fine-tune takes the bare sentence. This field exists for
  // checkpoints like mT5-small that need a task tag, not for every model.
});

await rewriter.rewrite('She go to school every day .');
// { text: 'She goes to school every day.', truncated: false, decodeFailed: false,
//   guard: 'none' }
```

`promptPrefix` is concatenated to the sentence verbatim, with no separator added:
`''` means the bare sentence, and `'grammar:'` would need its own trailing space.
A prefix on a model that was not trained with one turns the correction into a
translation of a task tag.

## Outcomes

Four outcomes, deliberately not one value:

| Situation | What happens |
| --- | --- |
| decoder emits `eos` | `{ text, truncated: false }` |
| decoder hits `maxNewTokens` | `text` is **the input**, `truncated: true` |
| `cancel()` during the run | rejects with `REQUEST_CANCELLED`; no partial sentence |
| peak memory over `memoryBudgetBytes` | rejects with `MEMORY_LIMIT_EXCEEDED`; no partial sentence |

A truncated decode is not "a shorter correction" — it is an unknown one — so it
falls back to the original sentence and says so. Cancellation is not a result at
all: returning the original text there would tell the caller "nothing needed
changing" when the truth is "we stopped". Both fallbacks share one rule: `text`
is only ever a rewrite that actually finished.

## The output guard

One rule runs on a decode that finished, and `guard` says whether it fired:

| `guard` | Meaning |
| --- | --- |
| `none` | the model's own text came back untouched — also what both fallbacks report, because there the text is the input |
| `trailing-ellipsis` | the artifact ended the sentence with a `...` the source did not have, and it was removed |

The rule exists because of a measured artifact defect, not a theory about model
output. What it deliberately does **not** do is judge over-correction: a length or
similarity threshold would fire on legitimate rewrites and reject them, trading a
visible wrong answer for an invisible missing one. That threshold belongs to the
caller.

## Model selection

The package ships no weights, so choosing a checkpoint is the caller's decision —
`benchmarks/seq2seq-gec/` exists to make that decision evidence-based rather than a
paraphrase of a model card. It holds a generated `results.json` (bytes, digests,
latency, scores, decode defects) and a README that reads the table; every number
comes from the export/quantize/screen scripts under `scripts/`, and the reproduce
commands are in that README.
