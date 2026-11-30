"""Replay locked validation selections and score the test partition once."""

import argparse
import json
import math
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from baselines import fit_baseline
from finetune import (
    FULL,
    MAX_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    load_model,
    load_pretrained,
    make_loader,
    save_model,
    train_model,
)
from prepare import LABEL_TO_ID, SPLIT_SEED, sample_training, split_tickets
from run_experiments import BASELINE_PARAMETERS, EXPECTED, load_results

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
SELECTION = REPORTS / "selection.json"
FINAL = REPORTS / "final.json"
MODEL = ROOT / "model"
OWN_MESSAGES = ROOT / "data" / "own_messages.csv"
LABELS = list(LABEL_TO_ID)
METHODS = ("majority", "tfidf_logistic", FULL)
SIZE = 300
SEED = 2026


def lock_selection(results_path):
    results = load_results(results_path)
    if len(results) != len(EXPECTED):
        raise ValueError("The primary validation grid is incomplete")
    selections = {}
    for method in METHODS:
        group = results[results.method.eq(method) & results.training_size.eq(SIZE)]
        row = group[group.seed.eq(SEED)].iloc[0]
        selections[method] = {
            "training_size": SIZE,
            "seed": SEED,
            "hyperparameters": json.loads(row.hyperparameters),
            "validation_accuracy": row.validation_accuracy,
            "validation_macro_f1": row.validation_macro_f1,
            "mean_validation_accuracy": group.validation_accuracy.mean(),
            "min_validation_accuracy": group.validation_accuracy.min(),
            "max_validation_accuracy": group.validation_accuracy.max(),
            "epoch_metrics": json.loads(row.epoch_metrics),
        }
    return {
        "split_seed": SPLIT_SEED,
        "results_sha256": sha256(results_path.read_bytes()).hexdigest(),
        "rationale": (
            "Select the strongest baseline and fine-tuned method using mean validation "
            "accuracy across seeds, with mean macro F1 as a tie-breaker. "
            "Use prespecified seed 2026 for every model."
        ),
        "models": selections,
    }


def verify_metrics(actual, expected):
    for name in ("validation_accuracy", "validation_macro_f1"):
        if not math.isclose(actual[name], expected[name], rel_tol=0, abs_tol=1e-12):
            raise RuntimeError(f"Validation replay differs for {name}")


def replay_transformer(sample, validation, selection):
    params = selection["hyperparameters"]
    expected = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "encoder_frozen": False,
        "max_length": MAX_LENGTH,
        "optimizer": "AdamW",
    }
    if any(params[key] != value for key, value in expected.items()):
        raise ValueError(
            "The locked DistilBERT settings differ from the implementation"
        )
    torch.set_num_threads(params["cpu_threads"])
    model, tokenizer = load_pretrained(selection["seed"])
    validation_ids = []

    def capture_predictions(layer, inputs, output):
        if not layer.training:
            validation_ids.extend(output.argmax(dim=-1).tolist())

    handle = model.classifier.register_forward_hook(capture_predictions)
    try:
        result = train_model(
            model,
            tokenizer,
            sample,
            validation,
            FULL,
            selection["seed"],
            epochs=params["epochs"],
            batch_size=params["batch_size"],
            learning_rate=params["learning_rate"],
        )
    finally:
        handle.remove()
    history = [asdict(epoch) for epoch in result.history]
    for actual, recorded in zip(history, selection["epoch_metrics"], strict=True):
        verify_metrics(actual, recorded)
        if not math.isclose(
            actual["training_loss"], recorded["training_loss"], abs_tol=1e-7
        ):
            raise RuntimeError("Training loss differs from the locked experiment")
    verify_metrics(history[-1], selection)
    if len(validation_ids) != len(validation) * params["epochs"]:
        raise RuntimeError("Validation prediction capture is incomplete")
    predictions = [LABELS[index] for index in validation_ids[-len(validation) :]]
    return model, tokenizer, history, predictions


def predict_transformer(model, tokenizer, frame, batch_size):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for batch in make_loader(frame, tokenizer, batch_size=batch_size):
            batch.pop("labels")
            predictions.extend(
                LABELS[index] for index in model(**batch).logits.argmax(-1).tolist()
            )
    return predictions


def scores(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(
            f1_score(
                labels, predictions, labels=LABELS, average="macro", zero_division=0
            )
        ),
    }


def evaluate_predictions(frame, predictions, sample):
    truth = frame["label"].tolist()
    report = classification_report(
        truth,
        predictions,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    seen = frame["text"].isin(sample["text"]).tolist()
    overlap = {}
    for key, flag in (
        ("seen_in_training_sample", True),
        ("unseen_in_training_sample", False),
    ):
        pairs = [
            (label, pred)
            for label, pred, match in zip(truth, predictions, seen, strict=True)
            if match == flag
        ]
        overlap[key] = {"records": len(pairs)}
        if pairs:
            y, predicted = zip(*pairs, strict=True)
            overlap[key].update(scores(y, predicted))
    return {
        **scores(truth, predictions),
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(
            truth, predictions, labels=LABELS
        ).tolist(),
        "exact_text_overlap": overlap,
    }


def dataset_diagnostics(sample, validation, test, training):
    partitions = {"training": training, "validation": validation, "test": test}
    all_rows = pd.concat(partitions.values())
    conflicting = all_rows.groupby("text").label.nunique().gt(1)
    return {
        "distinct_text_overlap": {
            "training_validation": len(set(training.text) & set(validation.text)),
            "training_test": len(set(training.text) & set(test.text)),
            "validation_test": len(set(validation.text) & set(test.text)),
            "sample_validation": len(set(sample.text) & set(validation.text)),
            "sample_test": len(set(sample.text) & set(test.text)),
        },
        "distinct_texts_with_conflicting_labels": int(conflicting.sum()),
        "records_with_conflicting_text": {
            name: int(frame.text.isin(conflicting[conflicting].index).sum())
            for name, frame in partitions.items()
        },
    }


def load_own_messages(path):
    if not path.exists():
        return None, {"status": "pending", "reason": "data/own_messages.csv is missing"}
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, UnicodeError, pd.errors.ParserError):
        return None, {"status": "invalid", "reason": "Could not read the student CSV"}
    if (
        list(frame.columns) != ["text", "label"]
        or not isinstance(frame.index, pd.RangeIndex)
        or frame.text.str.strip().eq("").any()
    ):
        return None, {
            "status": "invalid",
            "reason": "Expected text,label and nonblank messages",
        }
    if frame.label.value_counts().to_dict() != dict.fromkeys(LABELS, 10):
        return None, {"status": "invalid", "reason": "Expected 10 messages per label"}
    return frame, {"status": "evaluated", "records": len(frame)}


def plot_confusion_matrices(test_results, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    titles = ("Majority", "TF-IDF + logistic", "DistilBERT full")
    for method, title, axis in zip(METHODS, titles, axes, strict=True):
        matrix = np.asarray(test_results[method]["confusion_matrix"])
        ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
            ax=axis,
            cmap="Blues",
            colorbar=False,
            xticks_rotation=35,
        )
        axis.set_title(title)
    fig.suptitle("Fixed test split · confusion matrices")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_final_evaluation():
    if FINAL.exists():
        raise FileExistsError("Final evaluation already recorded or started")
    selection = lock_selection(REPORTS / "results.csv")
    locked_json = json.dumps(selection, indent=2) + "\n"
    if not SELECTION.exists():
        with SELECTION.open("x") as output:
            output.write(locked_json)
    if SELECTION.read_text() != locked_json:
        raise RuntimeError(
            "The existing selection lock differs from the validation grid"
        )
    print("Selection locked before accessing the test partition.", flush=True)

    partitions = split_tickets(selection["split_seed"])
    training, validation = partitions["training"], partitions["validation"]
    sample = sample_training(training, SIZE, SEED)
    classifiers = {}
    validation_results = {}
    for method in METHODS[:2]:
        locked = selection["models"][method]
        params = BASELINE_PARAMETERS[method].copy()
        if method == "tfidf_logistic":
            params["random_state"] = locked["seed"]
        if params != locked["hyperparameters"]:
            raise ValueError(f"Validation hyperparameters differ for {method}")
        classifier = fit_baseline(method, sample, locked["seed"])
        classifiers[method] = classifier
        predictions = classifier.predict(validation["text"]).tolist()
        measures = scores(validation.label, predictions)
        verify_metrics(
            {f"validation_{key}": value for key, value in measures.items()}, locked
        )
        validation_results[method] = evaluate_predictions(
            validation, predictions, sample
        )

    locked = selection["models"][FULL]
    model, tokenizer, history, predictions = replay_transformer(
        sample, validation, locked
    )
    validation_results[FULL] = evaluate_predictions(validation, predictions, sample)
    print(
        "All selected models reproduced their recorded validation scores.", flush=True
    )

    save_model(model, tokenizer, MODEL)
    student, student_status = load_own_messages(OWN_MESSAGES)
    # Exclusive creation prevents re-scoring, including after an interrupted evaluation.
    with FINAL.open("x") as output:
        test = partitions["test"]
        test_predictions = {
            method: clf.predict(test["text"]).tolist()
            for method, clf in classifiers.items()
        }
        batch_size = locked["hyperparameters"]["batch_size"]
        test_predictions[FULL] = predict_transformer(model, tokenizer, test, batch_size)
        test_results = {
            method: evaluate_predictions(test, preds, sample)
            for method, preds in test_predictions.items()
        }
        if student is not None:
            student_predictions = predict_transformer(
                model, tokenizer, student, batch_size
            )
            student_status["metrics"] = evaluate_predictions(
                student, student_predictions, sample
            )
        json.dump(
            {
                "selection": selection,
                "label_order": LABELS,
                "test_records": len(test),
                "validation": validation_results,
                "validation_epoch_history": history,
                "test": test_results,
                "diagnostics": dataset_diagnostics(sample, validation, test, training),
                "student_messages": student_status,
            },
            output,
            indent=2,
        )
        output.write("\n")
    plot_confusion_matrices(test_results, REPORTS / "confusion_matrix.png")
    print("Wrote final metrics and confusion matrices.", flush=True)


def evaluate_student_messages():
    """Score the optional student CSV with the saved model and no test predictions."""
    report = json.loads(FINAL.read_text())
    destination = REPORTS / "own_messages.json"
    if report["student_messages"]["status"] == "evaluated" or destination.exists():
        raise FileExistsError("Student evaluation already recorded or started")
    frame, status = load_own_messages(OWN_MESSAGES)
    if frame is None:
        print(status["reason"])
        return
    locked = report["selection"]["models"][FULL]
    torch.set_num_threads(locked["hyperparameters"]["cpu_threads"])
    model, tokenizer = load_model(MODEL)
    if model.config.label2id != LABEL_TO_ID:
        raise RuntimeError("Saved model label mapping differs from the locked model")
    with destination.open("x", encoding="utf-8") as output:
        predictions = predict_transformer(
            model, tokenizer, frame, locked["hyperparameters"]["batch_size"]
        )
        status["metrics"] = scores(frame["label"], predictions)
        json.dump(status, output, indent=2)
        output.write("\n")
    print("Wrote the held-out student evaluation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-only", action="store_true")
    args = parser.parse_args()
    if args.student_only:
        evaluate_student_messages()
    else:
        run_final_evaluation()
