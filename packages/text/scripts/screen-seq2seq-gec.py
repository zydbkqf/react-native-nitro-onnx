#!/usr/bin/env python3
"""Score an exported seq2seq pair on the GEC screening set.

A screening set, not the §12 baseline: it ranks candidate artifacts against each
other, and it is too small (24 scored + 10 clean) to publish a rate. The
baseline is a separate, larger, stable artifact that does not exist yet — see
`dev/P2-gaps.md` §12 for what it has to contain.

Gold carries variants where more than one correction is defensible
(`Yesterday I go to the park .` may legitimately become `Yesterday, I went ...`),
and sentences whose tense is genuinely ambiguous without context are decoded and
printed but never scored. Scoring those measures the grader's preference: the
first run of this set marked `The cat sleep on the mat .` as a miss for answering
`slept` instead of `sleeps`, when both are correct English and the sentence says
nothing about when.

Two adverbial variants replace that ambiguity with a single right answer:
`... last night` must become `slept`, `... every day` must become `sleeps`.

Needs onnxruntime and transformers (the dev environment used for export).

    python3 screen-seq2seq-gec.py --dirs /tmp/seq2seq-gec-int8b /tmp/seq2seq-mini-int8b
"""

import argparse
import re

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

# (input, accepted outputs): every input here has one defensible correction.
CASES = [
    ("She go to school every day .", ["She goes to school every day."]),
    ("I has a apple .", ["I have an apple."]),
    ("He don't like coffee .", ["He doesn't like coffee."]),
    ("My friend have two dog .", ["My friend has two dogs."]),
    ("This is more better than that .", ["This is better than that."]),
    ("She can sings very well .", ["She can sing very well."]),
    ("I am agree with you .", ["I agree with you."]),
    ("Yesterday I go to the park .",
     ["Yesterday I went to the park.", "Yesterday, I went to the park."]),
    ("There is three book on the table .", ["There are three books on the table."]),
    ("The childrens are playing outside .", ["The children are playing outside."]),
    ("I look forward to meet you .", ["I look forward to meeting you."]),
    ("He suggested to go home .", ["He suggested going home."]),
    ("If I will see him , I will tell him .",
     ["If I see him, I will tell him.", "If I see him, I will tell him"]),
    ("Each of the student have a book .", ["Each of the students has a book."]),
    ("The informations are useful .", ["The information is useful."]),
    ("I have been to Japan last year .", ["I went to Japan last year."]),
    ("She is married with a doctor .", ["She is married to a doctor."]),
    ("He is good in math .", ["He is good at math."]),
    ("She don't have some money .", ["She doesn't have any money."]),
    ("We was very tired yesterday .", ["We were very tired yesterday."]),
    # Disambiguated by an adverbial, so the tense is no longer a matter of taste.
    ("The cat sleep on the mat last night .", ["The cat slept on the mat last night."]),
    ("The cat sleep on the mat every day .", ["The cat sleeps on the mat every day."]),
    ("The dog bark at the mailman last night .", ["The dog barked at the mailman last night."]),
    ("The dog bark at the mailman every morning .", ["The dog barks at the mailman every morning."]),
]

CLEAN = [
    "She goes to school every day .",
    "I have an apple .",
    "The cat sleeps on the mat .",
    "He doesn't like coffee .",
    "We went to the beach last weekend .",
    "They have been waiting for an hour .",
    "This book is more interesting than that one .",
    "She sings very well .",
    "I agree with you .",
    "My friends have two dogs .",
]

# Decoded and printed, never scored: more than one reading is grammatical.
AMBIGUOUS = [
    "The cat sleep on the mat .",
    "There is many people in the room .",
]


def normalise(text):
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


def load_pair(directory):
    tokenizer = AutoTokenizer.from_pretrained(directory)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    encoder = ort.InferenceSession(
        f"{directory}/encoder.onnx", options, providers=["CPUExecutionProvider"])
    decoder = ort.InferenceSession(
        f"{directory}/decoder.onnx", options, providers=["CPUExecutionProvider"])
    return tokenizer, encoder, decoder


def greedy(tokenizer, encoder, decoder, text, max_new_tokens=32):
    """Re-feed the whole decoder prefix each step, like the C++ engine does."""
    ids = tokenizer(text, return_tensors="np")["input_ids"].astype(np.int64)
    hidden = encoder.run(
        None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0]
    fed = [0]
    out = []
    for _ in range(max_new_tokens):
        logits = decoder.run(
            None,
            {
                "decoder_input_ids": np.array([fed], dtype=np.int64),
                "encoder_hidden_states": hidden,
            },
        )[0]
        nxt = int(np.argmax(logits[0, -1]))
        if nxt == 1:
            break
        out.append(nxt)
        fed.append(nxt)
    return tokenizer.decode(out, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", nargs="+", required=True,
                        help="exported artifact directories (encoder/decoder/tokenizer.json)")
    args = parser.parse_args()

    rows = []
    for directory in args.dirs:
        tokenizer, encoder, decoder = load_pair(directory)
        run = lambda text: greedy(tokenizer, encoder, decoder, text)

        misses = []
        for text, accepted in CASES:
            got = run(text)
            if normalise(got) not in {normalise(gold) for gold in accepted}:
                misses.append((text, accepted[0], got))

        changed = []
        for text in CLEAN:
            got = run(text)
            if normalise(got) != normalise(text):
                changed.append((text, got))

        ambiguous = [(text, run(text)) for text in AMBIGUOUS]

        rows.append((directory, len(CASES) - len(misses), len(CLEAN) - len(changed)))
        print(f"\n### {directory}")
        print(f"EM {len(CASES) - len(misses)}/{len(CASES)}   "
              f"clean left alone {len(CLEAN) - len(changed)}/{len(CLEAN)}")
        for text, gold, got in misses:
            print(f"!! {text}\n     want: {gold}\n     got : {got}")
        for text, got in changed:
            print(f"!! over-corrected {text}\n     got : {got}")
        for text, got in ambiguous:
            print(f"-- ambiguous {text}\n     got : {got}")

    print("\n=== summary ===")
    for directory, em, clean in rows:
        print(f"{em:>3}/{len(CASES)}  clean {clean:>2}/{len(CLEAN)}  {directory}")


if __name__ == "__main__":
    main()