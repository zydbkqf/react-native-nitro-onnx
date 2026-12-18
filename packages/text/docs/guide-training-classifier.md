# Training an Intent / Text Classifier

The package loads an ONNX model plus a `tokenizer.json` at runtime; it ships no
fine-tuned weights. Train an intent or text classifier outside the app, export it
to ONNX together with the tokenizer, then load it on device.

## Official upstream

These are the authoritative references for fine-tuning and export:

- [Text classification – Hugging Face Transformers](https://huggingface.co/docs/transformers/en/tasks/text_classification)
  — dataset, `label2id`, `Trainer`, evaluation.
- [ONNX exporter – Optimum](https://huggingface.co/docs/optimum/main/en/exporters/onnx/overview)
  — `optimum-cli` ONNX export and task selection.

An embedding encoder and an NLI cross-encoder follow the same encoder export;
see [Embeddings, classification and NER](./examples/02-embeddings-and-classification.md)
for the load shape.

## Dataset

- Map each intent label to a stable integer in `label2id`; keep `id2label` in
  output order for the runtime `id2label` array.
- Split balanced train/validation sets; keep class order identical between
  training and the runtime label list.

## Fine-tune

```python
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import accuracy_score, f1_score

ckpt = "distilbert-base-uncased"
labels = ["billing", "greeting", "refund", "shipping"]
label2id = {label: i for i, label in enumerate(labels)}

tokenizer = AutoTokenizer.from_pretrained(ckpt)
model = AutoModelForSequenceClassification.from_pretrained(
    ckpt, num_labels=len(labels), label2id=label2id
)

def tokenize(batch):
    return tokenizer(batch["text"], truncation=True, max_length=128)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }

ds = load_dataset("your-org/intent-dataset")
ds = ds.map(tokenize, batched=True)

args = TrainingArguments(
    output_dir="./intent-ckpt",
    eval_strategy="epoch",          # evaluate the validation split each epoch
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
)

trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    args=args,
    train_dataset=ds["train"],
    eval_dataset=ds["validation"],  # validation split is actually evaluated
    compute_metrics=compute_metrics,
)
trainer.train()
trainer.evaluate()
model.save_pretrained("./intent-ckpt")
tokenizer.save_pretrained("./intent-ckpt")
```

The `validation` split is passed to `eval_dataset` and evaluated with
`eval_strategy="epoch"`; do not drop it when the dataset only carries a `train`
split — split a held-out validation slice first and keep the two sets disjoint.

## Export ONNX and tokenizer

```bash
pip install "optimum[onnx]"

optimum-cli export onnx \
  --model ./intent-ckpt \
  --task text-classification \
  --output onnx/
```

- Keep `tokenizer.json` (and any vocab/merges files the tokenizer references)
  next to `model.onnx`; the runtime loads the tokenizer config from the same
  model directory.
- For an **embedding encoder**, export the encoder without a classification
  head and use `last_hidden_state` with mean pooling and normalization; see
  [example 02](./examples/02-embeddings-and-classification.md#embeddings--similarity).

## Package contract checklist

Before loading, confirm against the classifier/encoder config:

- **Inputs** match the actual ONNX names: typically `input_ids` and
  `attention_mask`; verify them with a tool like Netron rather than assuming
  defaults.
- **Classification output** is `logits`; pass `id2label` in model output order.
  For NER, set `labelScheme` to match the BIO/BIOES tag set.
- **Embedding output** is `last_hidden_state`; set `pooling: "mean"` and
  `normalize: true` when the runtime vector is compared by cosine similarity.
- `maxSequenceLength`, padding side, and dynamic batch/sequence flags match
  the exported graph; a fixed-batch model rejects batched calls.
- Confirm the vector length and label count on device; verify the model license
  before bundling or downloading it at runtime.

## Next

- [2. Embeddings, classification and NER](./examples/02-embeddings-and-classification.md)
  — load the exported model and classify / encode on device.
