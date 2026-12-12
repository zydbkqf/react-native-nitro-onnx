#!/usr/bin/env python3
"""Builds the two toy graphs the on-device P24 probe uses.

The probe needs a classifier and a pos model that are *deterministic*: an
assertion is only worth writing if it can name the answer. Both graphs are
therefore constant-producing on purpose.

- classifier: `logits = [2.0, 1.0]` for every input, so softmax gives
  0.7310586 / 0.2689414. It depends on both inputs by a zero-weighted sum, so
  neither gets folded away and dropped from the graph.
- pos: token id % 4 selects one of four UD tags, so a tag is reproducible
  without reimplementing the tokenizer in the probe.

The classifier is exported with `save_as_external_data=True`: that is the whole
point of P24 - `TextClassifier` loads by path, so the shard has to resolve.

    python3 build_toy_models.py --out dist/     # writes dist/toy-cls, dist/toy-pos

Copy `dist/toy-cls` and `dist/toy-pos` into the probe's `dep/` directory, and
`tokenizer.json` (any tokenizer whose vocab covers the ids you feed) next to it.
Requires torch + onnx; the probe environment already has both in /tmp/mtenv.
"""
import argparse
import os
import shutil

import onnx
import torch
import torch.nn as nn

VOCAB = 32128


class Classifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # 1024 floats is enough to make the shard a real file rather than an
        # empty one; the value is irrelevant because it is multiplied by zero.
        self.w = nn.Parameter(torch.full((1024,), 0.5))

    def forward(self, input_ids, attention_mask):
        batch = input_ids.shape[0]
        zero = self.w.sum() * 0.0
        mask_zero = attention_mask.to(torch.float32).sum(dim=1, keepdim=True) * 0.0
        ids_zero = input_ids.to(torch.float32).sum(dim=1, keepdim=True) * 0.0
        best = (zero + 2.0) + mask_zero + ids_zero
        other = (zero + 1.0) + mask_zero + ids_zero
        return torch.cat([best, other], dim=1)


class Encoder(nn.Module):
    """Token embeddings that are a basis vector by token id % 4.

    Mean pooling then only depends on the mix of id classes in the row, so a
    normalised embedding is a number the probe can predict rather than a blob it
    can only check the length of.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        table = torch.zeros((VOCAB, dim), dtype=torch.float32)
        for i in range(VOCAB):
            for j in range(dim):
                table[i, j] = 6.0 if i % dim == j else 0.0
        self.table = table

    def forward(self, input_ids, attention_mask):
        rows = torch.nn.functional.embedding(input_ids, self.table)
        mask = attention_mask.to(torch.float32).unsqueeze(-1)
        return rows * mask


class NerTagger(nn.Module):
    """Token id % 3 -> O / B-PER / O, so no entity ever spans two words.

    An I- tag would need the graph to know where words begin, which a table
    cannot express; keeping the middle class as B- means every entity the probe
    sees is one word, and a wrong span shows up as a span mismatch rather than as
    a plausible-looking merge.
    """

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.table = table

    def forward(self, input_ids, attention_mask):
        zero = attention_mask.to(torch.float32).sum() * 0.0
        return torch.nn.functional.embedding(input_ids, self.table) * 10.0 + zero


class Reranker(nn.Module):
    """One logit per pair, constant, so sigmoid(2.0) is a number to assert."""

    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.full((1024,), 0.5))

    def forward(self, input_ids, attention_mask):
        batch = input_ids.shape[0]
        zero = self.w.sum() * 0.0
        mask_zero = attention_mask.to(torch.float32).sum(dim=1, keepdim=True) * 0.0
        ids_zero = input_ids.to(torch.float32).sum(dim=1, keepdim=True) * 0.0
        return (zero + 2.0) + mask_zero + ids_zero


class PosTagger(nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.table = table

    def forward(self, input_ids, attention_mask):
        zero = attention_mask.to(torch.float32).sum() * 0.0
        return torch.nn.functional.embedding(input_ids, self.table) * 10.0 + zero


def export(model: nn.Module, path: str, dynamic_logits: dict, output_name: str = "logits") -> None:
    ids = torch.ones((2, 8), dtype=torch.int64)
    mask = torch.ones((2, 8), dtype=torch.int64)
    torch.onnx.export(
        model,
        (ids, mask),
        path,
        opset_version=17,
        input_names=["input_ids", "attention_mask"],
        output_names=[output_name],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            output_name: dynamic_logits,
        },
        # onnxscript is not installed in the probe environment; the legacy
        # exporter produces the same graph for these two trivial models.
        dynamo=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="dist")
    args = parser.parse_args()

    src = os.path.join(args.out, "src")
    os.makedirs(src, exist_ok=True)
    cls_plain = os.path.join(src, "cls.onnx")
    export(Classifier(), cls_plain, {0: "batch"})

    table = torch.zeros((VOCAB, 4), dtype=torch.float32)
    for i in range(VOCAB):
        table[i, i % 4] = 1.0
    pos_plain = os.path.join(src, "pos.onnx")
    export(PosTagger(table), pos_plain, {0: "batch", 1: "sequence"})

    cls_dir = os.path.join(args.out, "toy-cls")
    os.makedirs(cls_dir, exist_ok=True)
    onnx.save_model(
        onnx.load(cls_plain),
        os.path.join(cls_dir, "cls.onnx"),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="cls.data",
        size_threshold=0,
    )

    pos_dir = os.path.join(args.out, "toy-pos")
    os.makedirs(pos_dir, exist_ok=True)
    shutil.copy(pos_plain, os.path.join(pos_dir, "pos.onnx"))

    ner_table = torch.zeros((VOCAB, 3), dtype=torch.float32)
    for i in range(VOCAB):
        ner_table[i, [0, 1, 0][i % 3]] = 1.0
    ner_dir = os.path.join(args.out, "toy-ner")
    os.makedirs(ner_dir, exist_ok=True)
    export(NerTagger(ner_table), os.path.join(ner_dir, "ner.onnx"), {0: "batch", 1: "sequence"})

    encoder_dir = os.path.join(args.out, "toy-encoder")
    os.makedirs(encoder_dir, exist_ok=True)
    export(Encoder(4), os.path.join(encoder_dir, "encoder.onnx"), {0: "batch", 1: "sequence"},
           output_name="token_embeddings")

    rerank_dir = os.path.join(args.out, "toy-rerank")
    os.makedirs(rerank_dir, exist_ok=True)
    export(Reranker(), os.path.join(rerank_dir, "rerank.onnx"), {0: "batch"})

    for directory in (cls_dir, pos_dir, ner_dir, rerank_dir, encoder_dir):
        print(directory, sorted(os.listdir(directory)))


if __name__ == "__main__":
    main()