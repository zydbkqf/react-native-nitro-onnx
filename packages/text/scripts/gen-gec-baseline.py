#!/usr/bin/env python3
"""Generate packages/text/assets/gec-baseline.json from assets/gec-eval-config.json.

The baseline is a *measurement*, not a setting. Everything that can move a number
is either pinned in the config (eval set digest, artifact digests, decode params,
metric implementation, thread counts) or measured here and written into the
product next to the number, so a later run can say "this differs because X".

    python3 gen-gec-baseline.py --dir /tmp/seq2seq-gec

What it refuses to do:

* generate anything when the eval set's digest or the artifacts' digests do not
  match the config - a changed input is a changed baseline, and that decision
  belongs in review, not in a silent overwrite;
* write a baseline when two independent runs disagree beyond the configured
  tolerance: it prints both runs and exits 1 (`stable: false` never lands).

To re-baseline after a reviewed config change, delete the old baseline and run
again; the deletion is the review trail.

Needs onnxruntime, transformers and nltk (the pinned GLEU implementation).
"""

import argparse
import hashlib
import json
import os
import platform
import re
import sys

import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer

import nltk
from nltk.translate.gleu_score import sentence_gleu

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fail(message):
    print("gen-gec-baseline: " + message, file=sys.stderr)
    raise SystemExit(1)


def normalise(text, pattern):
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+(?=[" + pattern + r"])", "", text)


def load_eval_set(config, package_root):
    path = os.path.join(package_root, config["evalSet"]["path"])
    if not os.path.exists(path):
        fail("eval set not found: " + path)
    digest = sha256_file(path)
    if digest != config["evalSet"]["sha256"]:
        fail("eval set digest " + digest + " != config " + config["evalSet"]["sha256"])
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    counted = {"error": 0, "clean": 0, "ambiguous": 0}
    for row in rows:
        counted[row["kind"]] += 1
    if counted != config["evalSet"]["counts"]:
        fail("eval set kinds " + json.dumps(counted) + " != config " + json.dumps(config["evalSet"]["counts"]))
    return path, rows


def verify_artifacts(config, directory):
    files = {}
    for artifact in config["model"]["artifacts"]:
        path = os.path.join(directory, artifact["name"])
        if not os.path.exists(path):
            fail("artifact missing: " + path)
        size = os.path.getsize(path)
        digest = sha256_file(path)
        if size != artifact["bytes"] or digest != artifact["sha256"]:
            fail(artifact["name"] + " is " + str(size) + " B / " + digest + ", config says " +
                 str(artifact["bytes"]) + " B / " + artifact["sha256"])
        files[artifact["name"]] = path
    return files


def build_sessions(config, files):
    options = ort.SessionOptions()
    options.intra_op_num_threads = config["runtime"]["intraOpThreads"]
    options.inter_op_num_threads = config["runtime"]["interOpThreads"]
    providers = [config["runtime"]["executionProvider"]]
    encoder = ort.InferenceSession(files["encoder.onnx"], options, providers=providers)
    decoder = ort.InferenceSession(files["decoder.onnx"], options, providers=providers)
    return encoder, decoder


def greedy(tokenizer, encoder, decoder, text, decode):
    ids = tokenizer(text, return_tensors="np")["input_ids"].astype(np.int64)
    hidden = encoder.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0]
    fed = [decode["decoderStart"]]
    out = []
    for _ in range(decode["maxNewTokens"]):
        logits = decoder.run(
            None,
            {
                "decoder_input_ids": np.array([fed], dtype=np.int64),
                "encoder_hidden_states": hidden,
            },
        )[0]
        nxt = int(np.argmax(logits[0, -1]))
        if nxt == decode["eos"]:
            break
        out.append(nxt)
        fed.append(nxt)
    return tokenizer.decode(out, skip_special_tokens=True)


def gleu_tokens(text, tool):
    text = text.lower() if tool["lowercase"] else text
    text = re.sub(tool["tokenizerRegex"], r" \1 ", text)
    return text.split()


def score(rows, outputs, config):
    tool = config["evalTool"]
    metric = config["metric"]
    pattern = ",.;:!?"
    em_hits = 0
    gleu_sum = 0.0
    scored = 0
    clean_total = 0
    clean_changed = 0
    skipped = []
    for row, output in zip(rows, outputs):
        if row["kind"] == "ambiguous":
            skipped.append({"id": row["id"], "reason": "ambiguous-without-context", "output": output})
            continue
        scored += 1
        guess = normalise(output, pattern)
        if row["kind"] == "error":
            gold = [normalise(candidate, pattern) for candidate in row["gold"]]
            em_hits += 1 if guess in gold else 0
        else:
            gold = [normalise(row["source"], pattern)]
            em_hits += 1 if guess == gold[0] else 0
            clean_total += 1
            if guess != gold[0]:
                clean_changed += 1
        hypothesis = gleu_tokens(output, tool)
        best = 0.0
        for candidate in gold:
            value = sentence_gleu(
                [gleu_tokens(candidate, tool)], hypothesis, min_len=tool["minLen"], max_len=tool["maxLen"])
            best = max(best, value)
        gleu_sum += best
    if scored == 0:
        fail("no scored rows")
    return {
        "metrics": {
            "exactMatch": {"value": em_hits / scored, "hits": em_hits, "scored": scored},
            "gleu": {"value": gleu_sum / scored, "scored": scored},
            "overCorrection": {
                "value": (clean_changed / clean_total) if clean_total else 0.0,
                "changed": clean_changed,
                "clean": clean_total,
            },
        },
        "sampleAccount": {
            "total": len(rows),
            "evaluated": scored,
            "skipped": len(skipped),
            "failed": 0,
            "skippedDetail": skipped,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(PACKAGE_ROOT, "assets", "gec-eval-config.json"))
    parser.add_argument("--out", default=os.path.join(PACKAGE_ROOT, "assets", "gec-baseline.json"))
    parser.add_argument("--dir", required=True, help="directory holding the artifacts named in the config")
    parser.add_argument("--print-only", action="store_true", help="score and print, write nothing")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as handle:
        config = json.load(handle)

    eval_path, rows = load_eval_set(config, PACKAGE_ROOT)
    files = verify_artifacts(config, args.dir)
    encoder, decoder = build_sessions(config, files)
    tokenizer = AutoTokenizer.from_pretrained(args.dir)

    inputs_hash = hashlib.sha256()
    inputs_hash.update(config["evalSet"]["sha256"].encode())
    for artifact in config["model"]["artifacts"]:
        inputs_hash.update(artifact["sha256"].encode())
    inputs_hash.update(json.dumps(config["decode"], sort_keys=True).encode())
    inputs_hash.update(json.dumps(config["runtime"], sort_keys=True).encode())
    inputs_hash.update(json.dumps(config["evalTool"], sort_keys=True).encode())
    inputs_digest = inputs_hash.hexdigest()

    if os.path.exists(args.out) and not args.print_only:
        with open(args.out, encoding="utf-8") as handle:
            existing = json.load(handle)
        if existing.get("inputsHash") != inputs_digest:
            fail("inputs changed since " + args.out + " was generated. Delete that file after the "
                 "config change is reviewed, then run again; this script will not overwrite it.")

    runs = []
    for _ in range(config["stability"]["runs"]):
        outputs = [greedy(tokenizer, encoder, decoder, row["source"], config["decode"]) for row in rows]
        runs.append(score(rows, outputs, config))

    tolerance = {key: value / 100.0 for key, value in config["stability"]["tolerancePp"].items()}
    first, last = runs[0]["metrics"], runs[-1]["metrics"]
    deltas = {
        key: abs(first[key]["value"] - last[key]["value"])
        for key in ("exactMatch", "gleu", "overCorrection")
    }
    stable = all(deltas[key] <= tolerance[key] for key in deltas)

    product = {
        "generatedBy": "packages/text/scripts/gen-gec-baseline.py",
        "generatedAt": None,
        "inputsHash": inputs_digest,
        "evalSet": {
            "name": config["evalSet"]["name"],
            "version": config["evalSet"]["version"],
            "path": config["evalSet"]["path"],
            "sha256": config["evalSet"]["sha256"],
            "counts": config["evalSet"]["counts"],
        },
        "model": config["model"],
        "runtime": dict(config["runtime"], measured={
            "onnxruntime": ort.__version__,
            "nltk": nltk.__version__,
            "python": platform.python_version(),
            "machine": platform.machine(),
        }),
        "decode": config["decode"],
        "evalTool": config["evalTool"],
        "metrics": {
            key: dict(first[key], threshold=config["metric"][key].get("threshold"))
            for key in ("exactMatch", "gleu", "overCorrection")
        },
        "sampleAccount": runs[-1]["sampleAccount"],
        "stability": {
            "runs": len(runs),
            "tolerancePp": config["stability"]["tolerancePp"],
            "deltasPp": {key: round(deltas[key] * 100, 4) for key in deltas},
            "stable": stable,
            "perRun": [run["metrics"] for run in runs],
        },
        "notes": [
            "Generated, not hand-edited: assets/gec-eval-config.json is the input, this file is the output.",
            "34 of the 36 sentences are scored; the 2 ambiguous ones are in sampleAccount.skippedDetail with their decoder output.",
            "Thresholds read relative for exactMatch (95%) and gleu (98%), absolute for overCorrection (+2pp) - the units differ on purpose.",
        ],
    }
    from datetime import datetime, timezone
    product["generatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    print(json.dumps({"metrics": product["metrics"], "stability": product["stability"]}, indent=2))
    if not stable:
        fail("runs disagree beyond the tolerance; the baseline was not written")
    if args.print_only:
        print("gen-gec-baseline: --print-only, nothing written", file=sys.stderr)
        return

    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(product, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    print("gen-gec-baseline: wrote " + args.out, file=sys.stderr)


if __name__ == "__main__":
    main()