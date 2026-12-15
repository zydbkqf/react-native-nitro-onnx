# Summarizer

Part of [`@react-native-nitro-onnx/text`](../../README.md). Extractive
summarization with TextRank; no model weights are required.

```ts
const summarizer = text.createSummarizer();
await summarizer.load({ maxSentences: 3 });
const summary = await summarizer.summarize(article, { maxLength: 120 });
```

`TextSummarizer.load()` re-commits config and is idempotent; it has no
`ALREADY_LOADED` state.
