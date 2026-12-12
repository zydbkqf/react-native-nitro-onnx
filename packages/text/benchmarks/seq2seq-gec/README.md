# seq2seq GEC benchmark

Measurements for `createRewriter()`. The package ships **no weights**: `load()`
takes three caller-supplied paths, so picking a checkpoint is the caller's
decision. This directory is what we measured, so that decision is not a guess and
not a paraphrase of a model card.

`results.json` is generated, not maintained by hand — every byte count, digest,
score and timing in it comes from the run described at the bottom of this file.

```ts
await rewriter.load({
  encoder: { path: '/models/gec-t5-small/encoder.onnx', base: 'ABSOLUTE' },
  decoder: { path: '/models/gec-t5-small/decoder.onnx', base: 'ABSOLUTE' },
  tokenizer: { path: '/models/gec-t5-small/tokenizer.json', base: 'ABSOLUTE' },
  specialTokens: { decoderStart: 0, eos: 1, pad: 0 },
  vocabSize: 32128,
  maxLength: 128,
  maxNewTokens: 32,
});
```

## Results

Apple M2, `onnxruntime` 1.32.0, `CPUExecutionProvider`, 1 thread. Latency is the
best of three passes over the 36 sentences below, encoder plus greedy decoder,
excluding load; one pass moved by up to 40% between runs on this machine, so the
best pass is reported and `results.json` keeps every pass for the spread
(3–15% within a run).

| build | bytes (2 graphs) | ms / sentence | EM / 24 | 10 correct left alone | int8 ids vs fp32 |
|---|---|---|---|---|---|
| `gec-t5-small-fp32` | 374,015,022 | 63.1 | 24/24 | 9/10 | — |
| `gec-t5-small-int8` | 94,129,391 | 20.6 | 24/24 | 9/10 | 10/10 |
| `t5-efficient-mini-fp32` | 223,854,289 | 35.5 | 23/24 | 10/10 | — |
| `t5-efficient-mini-int8` | 56,390,079 | 11.2 | 22/24 | 10/10 | 9/10 |
| `t5-efficient-tiny-fp32` | 128,356,017 | 19.9 | 21/24 | 10/10 | — |
| `t5-efficient-tiny-int8` | 32,507,069 | 6.3 | 21/24 | 10/10 | 10/10 |

All six share one `tokenizer.json` (1,387,490 bytes, sha `1d414b07…`): same
SentencePiece vocabulary, different weights. Bytes above are the two `.onnx`
files only.

Reading it as three trade-offs, in the order that decides them:

1. **int8 costs nothing on tiny** — 32.5 MB against 128 MB, identical output on
   all 34 sentences, same three misses. Its 21/24 is the checkpoint's own ceiling.
   Quantization here buys 3.2× speed and a quarter of the bytes for free.
2. **int8 costs one sentence on mini and none on `gec-t5_small`**, and is ~3×
   faster on both. `gec-t5_small` int8 answers every scored sentence correctly at
   94 MB; mini int8 answers 22 at 56 MB and is the fastest of the three at 11.2 ms
   — faster than tiny at fp32.
3. **`gec-t5_small` fails in the other direction.** Its one miss is
   over-correction: `They have been waiting for an hour .` becomes `had been`. A
   corrector that changes correct text is a different product decision from one
   that leaves an error in place, and it is the only build here that does it.

## What the two misses per model actually are

| symptom | builds | example |
|---|---|---|
| stray trailing `...` | both `t5-efficient` | `If I see him, I will tell him...` |
| subject-verb agreement unfixed | both `t5-efficient` | `There is three book on the table .` → `There is three books` |
| determiner unfixed | tiny | `She don't have some money .` → `She doesn't have some money` |
| over-correction | `gec-t5_small` | `They have been waiting` → `They had been waiting` |

The `...` is structural for that family, on both dtypes: it appends a truncated
span rather than a wrong word. Every number in the table above is raw model
output; the package's own output guard (`guard: 'trailing-ellipsis'`, see the
main README) removes that ellipsis before a caller sees it, so choosing either
`t5-efficient` checkpoint no longer means handling this defect yourself. What is
*not* guarded is the opposite failure — `gec-t5_small` changed a correct sentence
here — because telling a wrong correction from a right one is not a lexical
question. A caller that cannot show one needs its own check on length or
similarity; this table is where to decide whether it needs one.

## Two sentences are decoded but not scored

`The cat sleep on the mat .` and `There is many people in the room .` have no
time adverbial and no context, so `slept`/`sleeps` and `is/were` are all correct
English. Scoring them measures the grader's preference:

- `gec-t5_small` (fp32 and int8) answers `sleeps` and `were`;
- both `t5-efficient` checkpoints answer `slept` and `are`.

That difference is not a quality signal, and treating it as one produced a wrong
conclusion once already: the first version of this benchmark scored `slept` as a
miss for mini, which read as "quantization degraded the model". The check was
wrong, not the model.

The replacement cases are the same sentence plus an adverbial, where only one
answer is grammatical: `... last night` must become `slept`, `... every day` must
become `sleeps`. All six builds pass both. So the answer is not "both are right,
therefore nothing can be measured" — it is "context-free tense is not a test
case; put the context back in".

This also explains the one id-parity break. `quantize-seq2seq-onnx.py --check`
compares greedy ids, and mini's int8 build picks `sleeps` where fp32 picks
`slept` — an argmax tie between two correct answers. Parity failing means the
build cannot be verified id-for-id, not that it got worse. Where mini int8 does
lose a point it is elsewhere (`There is three books`), which the table shows.

## Licence

| checkpoint | licence | what a caller who ships the files owes |
|---|---|---|
| `Unbabel/gec-t5_small` | Apache-2.0 | keep the licence and NOTICE, state changes |
| `visheratin/t5-efficient-*-grammar-correction` | MIT | keep the copyright and permission notice |

`vennify/t5-base-grammar-correction` (CC-BY-NC-SA-4.0) and
`grammarly/coedit-large` (CC-BY-NC-4.0) are not in the table because a
correction feature in a shipped app is commercial use, and no quality number
makes a non-commercial licence usable. They were not exported.

The package itself carries no weights and therefore no model licence obligation;
the obligation attaches to whoever redistributes the exported files.

## Reproduce

`hf-mirror.com` is worth setting if Hugging Face is slow where you are.

```bash
export HF_ENDPOINT=https://hf-mirror.com
python3 scripts/export-seq2seq-onnx.py --model Unbabel/gec-t5_small --out /tmp/seq2seq-gec
python3 scripts/quantize-seq2seq-onnx.py --dir /tmp/seq2seq-gec --out /tmp/seq2seq-gec-int8 --check
```

Then the table:

```bash
python3 scripts/screen-seq2seq-gec.py --repeat 3 \
  --json benchmarks/seq2seq-gec/results.json \
  --run "gec-t5-small-int8|/tmp/seq2seq-gec-int8b|Unbabel/gec-t5_small|Apache-2.0|int8"
```

`--run` is `id|dir|checkpoint|licence|dtype` and repeats per row; bytes and
digests are read from the directory, so a rebuilt artifact cannot inherit an old
row's numbers. `--check` on the quantizer is what produces the parity column: it
writes `quantize-report.json` next to the artifact, and the screening script
reads it rather than re-deriving it.

## Limits of this table

- **Screening, not a baseline.** 24 scored sentences and 10 clean ones rank these
  six builds; they cannot support a rate. `n = 34` is why every score here is a
  count, not a percentage. `dev/P2-gaps.md` §12 defines the larger baseline
  (sentence EM, GLEU, over-correction rate) and none of it exists yet.
- **Sentence EM only.** GLEU is defined in the package README and not computed
  here; a near-miss and a wrong sentence both count as a miss above.
- **Desktop CPU, one thread.** These are not device numbers: on the iOS simulator
  the same `gec-t5_small` int8 pair loaded in ~330 ms and corrected three
  sentences in 27–102 ms, and tiny int8 in 9–14 ms. Android has no measurements
  at all — the host cannot run an emulator.
- **No CoreML / NNAPI / XNNPACK.** `CPUExecutionProvider` only, so the latency
  column says nothing about what an accelerated EP would give.