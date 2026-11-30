"""Generate and validate the model card from the saved evaluation artifacts."""

import argparse
import json
import re
from pathlib import Path

import yaml

from prepare import EXPERIMENT_SEEDS

ROOT = Path(__file__).resolve().parent
BASE_MODEL = "distilbert/distilbert-base-uncased"
REQUIRED_SECTIONS = (
    "Model description",
    "Intended use",
    "Training data",
    "Results",
    "Limitations",
    "License",
)
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
    "LICENSE",
)


def validate_model_card(text):
    headings = set(re.findall(r"^##\s+(.+?)\s*$", text, re.MULTILINE))
    missing = set(REQUIRED_SECTIONS) - headings
    if missing:
        raise ValueError(f"Missing model card sections: {', '.join(sorted(missing))}")
    match = re.match(r"\A---\n(.*?)\n---\n", text, re.DOTALL)
    metadata = yaml.safe_load(match.group(1)) if match else None
    expected = {
        "license": "apache-2.0",
        "base_model": BASE_MODEL,
        "pipeline_tag": "text-classification",
        "language": "en",
    }
    if (
        not isinstance(metadata, dict)
        or any(metadata.get(key) != value for key, value in expected.items())
        or not metadata.get("tags")
    ):
        raise ValueError("Missing or incorrect model card metadata")


def render_model_card(report, student_report=None):
    models = report["selection"]["models"]
    selected = models["distilbert_full"]
    params = selected["hyperparameters"]
    student = student_report or report["student_messages"]
    student_text = ""
    if student["status"] == "evaluated":
        metrics = student["metrics"]
        total = student["records"]
        correct = round(total * metrics["accuracy"])
        student_text = (
            f"\n\nI wrote {total} support messages and kept them out of training and "
            f"model selection. The model classified {correct}/{total} correctly "
            f"({metrics['accuracy']:.2%} accuracy, {metrics['macro_f1']:.4f} macro F1)."
            " [Evaluation results]"
            "(https://github.com/matthewkaya/lab09-fine-tune-and-publish/"
            "blob/main/reports/own_messages.json)."
        )
    method_names = {
        "majority": "Majority",
        "tfidf_logistic": "TF-IDF + logistic regression",
        "distilbert_full": "DistilBERT full fine-tuning",
    }
    rows = []
    for method, name in method_names.items():
        selection = models[method]
        test = report["test"][method]
        rows.append(
            f"| {name} | {selection['mean_validation_accuracy']:.4f} | "
            f"{selection['min_validation_accuracy']:.4f}–"
            f"{selection['max_validation_accuracy']:.4f} | "
            f"{test['accuracy']:.4f} | {test['macro_f1']:.4f} |"
        )
    comparison = "\n".join(rows)
    overlap = report["diagnostics"]["distinct_text_overlap"]
    conflicts = report["diagnostics"]["distinct_texts_with_conflicting_labels"]
    seeds = ", ".join(map(str, EXPERIMENT_SEEDS))
    return f"""---
license: apache-2.0
base_model: {params["model"]}
library_name: transformers
pipeline_tag: text-classification
language: en
tags:
- distilbert
- ticket-routing
- synthetic-data
---

# Lakeshore Ticket Sorter

## Model description

DistilBERT classifies bike-share support messages into `account`, `bike_fault`,
`billing`, or `station`. The full encoder was fine-tuned from revision
`{params["revision"]}`.

## Intended use

Assist human review of English-language bike-share support requests. The app
displays uncalibrated softmax scores.

## Training data

The instructor's `tickets_data.py` generator produced 1,200 synthetic tickets.
The fixed 60/20/20 stratified split used seed {report["selection"]["split_seed"]}
and yielded 720 training, 240 validation, and 240 test records. The model used
message text from
{selected["training_size"]} stratified training records.

## Training procedure

Experiments used seeds {seeds}. Final seed {selected["seed"]} was prespecified.
CPU training used {params["epochs"]} epochs, AdamW with weight decay 0.01, a constant
learning rate of {params["learning_rate"]}, and batch size {params["batch_size"]}.
Sequences were
truncated to {params["max_length"]} tokens and padded per batch.
The run used no scheduler, warmup, or gradient clipping.

## Results

At training size {selected["training_size"]}, validation accuracy is summarized
across the three seeds. Test scores come from the locked seed-{selected["seed"]}
models on {report["test_records"]} synthetic test records.

| Method | Mean val. accuracy | Val. min–max | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
{comparison}

The locked run reproduced validation accuracy of
{selected["validation_accuracy"]:.4f}.{student_text}

## Limitations

Training shares {overlap["training_validation"]} distinct exact texts with validation
and {overlap["training_test"]} with test.
Near-duplicate templates may also span partitions. There are {conflicts} distinct
texts with inconsistent labels. Synthetic results do not establish reliability
on real support tickets.

## License

Apache License 2.0. This package includes the license from the pinned
[upstream DistilBERT checkpoint](https://huggingface.co/{params["model"]}/tree/{params["revision"]})
and identifies the fine-tuning modification above.
"""


def model_package_files(directory):
    files = [directory / name for name in (*MODEL_FILES, "README.md")]
    if any(not path.is_file() or path.is_symlink() for path in files):
        raise ValueError(
            "Expected a complete licensed safetensors and tokenizer package"
        )
    validate_model_card((directory / "README.md").read_text())
    license_text = (directory / "LICENSE").read_text()
    if "Apache License" not in license_text or "Version 2.0" not in license_text:
        raise ValueError("The package must include the upstream Apache 2.0 license")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "model")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/final.json")
    args = parser.parse_args()
    if any(not (args.model_dir / name).is_file() for name in MODEL_FILES):
        parser.error(
            "Model directory must contain saved artifacts and upstream LICENSE"
        )
    student = args.report.with_name("own_messages.json")
    card = render_model_card(
        json.loads(args.report.read_text()),
        json.loads(student.read_text()) if student.exists() else None,
    )
    validate_model_card(card)
    path = args.model_dir / "README.md"
    path.write_text(card, encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
