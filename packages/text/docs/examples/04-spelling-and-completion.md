# Spelling and completion

Part of [`@react-native-nitro-onnx/text`](../../README.md).

## English spell checker

No paths: the packaged `en_US` pair is the default. Pass `dictionaries` to use
your own `.aff` / `.dic` instead; an empty array is `CONFIG_INVALID`, not
"none".

```ts
const spell = text.createSpellChecker();
await spell.load({ language: "en" });
const suggestions = await spell.check("speling");
```

Hunspell's suggestion ranking favours phonetic neighbours, so for a
transposition like `teh` the right word is outside the default five. Ask for
more candidates (`maxCandidates: 20`) or put your own ranking in front; do not
treat the first five as a UI-ready list.

## CJK spell checker

`spell/zh` ships the pinyin table, the confusion set and jieba's dictionary as the
word list, so `load({ ranking: "lexicon" })` with no paths is a working checker
on a device. `suggest()` candidates come from the confusion set and the pinyin
table; `ranking: "lexicon+ngram"` additionally needs an ngram model and the
NGRAM build.

## Completer

```ts
const completer = text.createCompleter();
await completer.load({ dictionary: { path: "/data/words.txt", base: "absolute" }, maxCandidates: 10 });
const candidates = await completer.complete("on-dev", { limit: 5 });
```
