# Semantic matcher

Part of [`@react-native-nitro-onnx/text`](../../README.md).
`createSemanticMatcher()` answers "does this answer say the same thing as any of
these references?" with a cross-encoder NLI model. It is not an embedding
comparison: every (answer, reference) pair runs through the model in both
directions, and the worse direction wins, so a one-sided entailment cannot pass
as a match.

```ts
const matcher = text.createSemanticMatcher();

await matcher.load({
  references: ['The cat sat on the mat.', 'The dog ran on the mat.'],
  nli: {
    task: 'nli',
    model: { base: 'bundle', path: 'dep/nli.onnx' },
    tokenizer: { tokenizer: { base: 'bundle', path: 'dep/tokenizer.json' }, padding: { tokenId: 0 } },
    inputs: { inputIds: 'input_ids', attentionMask: 'attention_mask' },
    outputs: { logits: 'logits' },
    id2label: ['entailment', 'neutral', 'contradiction'],
    maxBatchSize: 2,
    dynamicBatch: false,
    dynamicSequence: true,
    maxSequenceLength: 256,
  },
});

const result = await matcher.match('A cat was sitting on the mat.');
// result.label            'equivalent' | 'partial' | 'contradiction' | 'unrelated'
// result.bestReferenceIndex  absent when nothing was judged
// result.perReference     one row per reference, in the order you passed them
```

Three things the result says about itself:

- `truncation` is per side, and `truncationPolicy` echoes what was asked for. A
  pair that did not fit is still judged — cut, and reported as cut — instead of
  being rejected.
- `thresholds.source` is `call` when you passed `thresholds`, `builtin`
  otherwise. There is no `catalog` source yet: no model catalog ships with this
  package, so `provenance.catalogId` and `provenance.catalogEntryDigest` are
  empty strings rather than a plausible-looking id.
- `provenance.nliArtifactDigest` and `provenance.tokenizerDigest` are SHA-256 over
  the bytes actually read at `load()` time. The model is read once: the same
  buffer is hashed and handed to ONNX Runtime, so the digest identifies the bytes
  that produced the session rather than "whatever the path pointed at next".

Labels in `id2label` are matched by name, case-insensitively; the model's own
class order does not matter, but all three names must be present exactly once,
or `load()` fails with `CONFIG_INVALID`. `maxSequenceLength` is the shared
budget for the two sides — the split follows `truncationPolicy`, and `'error'`
turns a too-long pair into `INPUT_TOO_LONG` instead of a cut.

A blank answer is not an error: it returns `label: 'unrelated'`, `score: 0`, no
`perReference` rows, and no `bestReferenceIndex`.
