#!/usr/bin/env python3
"""Score exported seq2seq pairs on the GEC screening set, and emit the benchmark.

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
nothing about when. Two adverbial variants replace that ambiguity with a single
right answer: `... last night` must become `slept`, `... every day` must become
`sleeps`.

`--json` writes `benchmarks/seq2seq-gec/results.json`; every number in it is
measured here, and bytes and digests are read from the artifact directory, never
typed in. `--run` carries the facts a directory cannot tell you:

    --run id|dir|checkpoint|license|dtype

Needs onnxruntime and transformers (the dev environment used for export).

    python3 screen-seq2seq-gec.py --dirs /tmp/seq2seq-gec-int8b /tmp/seq2seq-mini-int8b
    python3 screen-seq2seq-gec.py --json ../benchmarks/seq2seq-gec/results.json \
        --run gec-t5-small-int8|/tmp/seq2seq-gec-int8b|Unbabel/gec-t5_small|Apache-2.0|int8
"""

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time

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

FILES = ("encoder.onnx", "decoder.onnx", "tokenizer.json")


def normalise(text):
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def id_parity(directory):
    """Whatever `quantize-seq2seq-onnx.py --check` left behind, if anything."""
    path = f"{directory}/quantize-report.json"
    if not os.path.exists(path):
        return None
    with open(path) as handle:
        report = json.load(handle)
    probes = report.get("probes", [])
    return {
        "matching": sum(1 for probe in probes if probe.get("match")),
        "probes": len(probes),
        "mismatchedInputs": [probe["input"] for probe in probes if not probe.get("match")],
        "opTypesToQuantize": report.get("opTypesToQuantize"),
        "source": "quantize-report.json",
    }


def score(directory, repeats=1):
    tokenizer, encoder, decoder = load_pair(directory)
    texts = [text for text, _ in CASES] + CLEAN + AMBIGUOUS

    answers = {}
    pass_means = []
    for index in range(max(1, repeats)):
        timings = []
        for text in texts:
            started = time.perf_counter()
            out = greedy(tokenizer, encoder, decoder, text)
            timings.append((time.perf_counter() - started) * 1000)
            if index == 0:
                answers[text] = out
        pass_means.append(statistics.fmean(timings))

    misses = []
    for text, accepted in CASES:
        got = answers[text]
        if normalise(got) not in {normalise(gold) for gold in accepted}:
            misses.append({"input": text, "want": accepted[0], "got": got})

    over_corrected = []
    for text in CLEAN:
        got = answers[text]
        if normalise(got) != normalise(text):
            over_corrected.append({"input": text, "got": got})

    ambiguous = []
    for text in AMBIGUOUS:
        got = answers[text]
        if normalise(got) != normalise(text):
            ambiguous.append({"input": text, "got": got})

    files = []
    for name in FILES:
        path = f"{directory}/{name}"
        files.append({"name": name, "bytes": os.path.getsize(path), "sha256": sha256(path)})

    return {
        "files": files,
        "totalBytes": sum(entry["bytes"] for entry in files if entry["name"].endswith(".onnx")),
        "latencyMs": {
            # Best of `--repeat` passes, not a mean of one: interference on this
            # machine is one-sided (it only adds time), and a single pass moved by
            # 40% between runs. Every pass is stored so the spread is visible.
            "best": round(min(pass_means), 1),
            "passMeans": [round(mean, 1) for mean in pass_means],
            "sentences": len(texts),
        },
        "em": {"passed": len(CASES) - len(misses), "total": len(CASES), "failures": misses},
        "cleanLeftAlone": {
            "passed": len(CLEAN) - len(over_corrected),
            "total": len(CLEAN),
            "overCorrected": over_corrected,
        },
        "ambiguous": {
            "note": "not scored: more than one reading is grammatical",
            "changed": ambiguous,
        },
        "idParity": id_parity(directory),
    }


def hardware():
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        chip = platform.processor() or platform.machine()
    return (f"{chip} / {platform.platform()} / onnxruntime {ort.__version__}, "
            f"CPUExecutionProvider, 1 thread")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", nargs="+", help="directories to print a text report for")
    parser.add_argument("--run", action="append", default=[],
                        metavar="id|dir|checkpoint|license|dtype",
                        help="one benchmark row; repeatable")
    parser.add_argument("--json", help="write machine-readable results here")
    parser.add_argument("--notes", default=None, help="free-form note stored with the JSON")
    parser.add_argument("--repeat", type=int, default=1,
                        help="timing passes per artifact; the best pass is reported (default 1)")
    args = parser.parse_args()

    runs = []
    for spec in args.run:
        parts = spec.split("|")
        if len(parts) != 5:
            sys.exit(f"--run wants id|dir|checkpoint|license|dtype, got {spec!r}")
        runs.append(dict(zip(("id", "dir", "checkpoint", "license", "dtype"), parts)))

    targets = args.dirs or [run["dir"] for run in runs]
    if not targets:
        sys.exit("nothing to do: pass --dirs and/or --run")

    scored = {}
    for directory in targets:
        scored[directory] = score(directory, args.repeat)
        row = scored[directory]
        print(f"\n### {directory}")
        print(f"EM {row['em']['passed']}/{row['em']['total']}   "
              f"clean left alone {row['cleanLeftAlone']['passed']}/{row['cleanLeftAlone']['total']}   "
              f"{row['latencyMs']['best']} ms/sentence")
        for miss in row["em"]["failures"]:
            print(f"!! {miss['input']}\n     want: {miss['want']}\n     got : {miss['got']}")
        for entry in row["cleanLeftAlone"]["overCorrected"]:
            print(f"!! over-corrected {entry['input']}\n     got : {entry['got']}")
        for entry in row["ambiguous"]["changed"]:
            print(f"-- ambiguous {entry['input']}\n     got : {entry['got']}")

    print("\n=== summary ===")
    for directory in targets:
        row = scored[directory]
        print(f"{row['em']['passed']:>3}/{row['em']['total']}  "
              f"clean {row['cleanLeftAlone']['passed']:>2}/{row['cleanLeftAlone']['total']}  "
              f"{row['latencyMs']['best']:>6} ms  {directory}")

    if args.json:
        payload = {
            "generatedBy": "packages/text/scripts/screen-seq2seq-gec.py",
            "environment": hardware(),
            "caseSet": {
                "scored": len(CASES),
                "clean": len(CLEAN),
                "ambiguousNotScored": len(AMBIGUOUS),
                "goldVariants": True,
                "note": ("screening set, not the §12 baseline: ranks artifacts, "
                         "does not publish a rate"),
            },
            "runs": [
                {**{key: run[key] for key in ("id", "checkpoint", "license", "dtype")},
                 **scored[run["dir"]]}
                for run in runs
            ],
        }
        if args.notes:
            payload["notes"] = args.notes
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()