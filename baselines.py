"""Train and compare text classification baselines on the fixed validation split."""

import json
from time import perf_counter

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from prepare import (
    EXPERIMENT_SEEDS,
    LABEL_TO_ID,
    SAMPLE_SIZES,
    SPLIT_SEED,
    sample_training,
    split_tickets,
)

METHODS = ("majority", "tfidf_logistic")


def fit_baseline(
    method: str, training_sample: pd.DataFrame, seed: int
) -> DummyClassifier | Pipeline:
    """Fit one baseline with sampled message text and target labels."""
    if method == "majority":
        model = DummyClassifier(strategy="most_frequent")
    elif method == "tfidf_logistic":
        model = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        ngram_range=(1, 2),
                        min_df=1,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
                ),
            ]
        )
    else:
        raise ValueError(f"Unknown baseline method: {method}")
    return model.fit(training_sample["text"], training_sample["label"])


def run_baseline(
    method: str, training_sample: pd.DataFrame, validation: pd.DataFrame, seed: int
) -> dict[str, str | int | float]:
    """Fit and score one run, timing training separately from validation."""
    start = perf_counter()
    model = fit_baseline(method, training_sample, seed)
    training_time = perf_counter() - start
    predictions = model.predict(validation["text"])
    labels = validation["label"]
    return {
        "method": method,
        "training_size": len(training_sample),
        "seed": seed,
        "validation_accuracy": float(accuracy_score(labels, predictions)),
        "validation_macro_f1": float(
            f1_score(labels, predictions, labels=list(LABEL_TO_ID), average="macro")
        ),
        "training_time_seconds": training_time,
    }


def run_baselines() -> pd.DataFrame:
    """Run both baselines on the same sample for every size and seed."""
    partitions = split_tickets(SPLIT_SEED)
    training = partitions["training"]
    validation = partitions["validation"]
    results = []
    for size in SAMPLE_SIZES:
        for seed in EXPERIMENT_SEEDS:
            sample = sample_training(training, size, seed)
            for method in METHODS:
                results.append(run_baseline(method, sample, validation, seed))
    return pd.DataFrame(results)


def summarize_baselines(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate validation metrics across the seeds for each method and size."""
    summary = results.groupby(["method", "training_size"], as_index=False).agg(
        mean_validation_accuracy=("validation_accuracy", "mean"),
        min_validation_accuracy=("validation_accuracy", "min"),
        max_validation_accuracy=("validation_accuracy", "max"),
        mean_validation_macro_f1=("validation_macro_f1", "mean"),
    )
    summary["accuracy_range"] = (
        summary["max_validation_accuracy"] - summary["min_validation_accuracy"]
    )
    return summary


if __name__ == "__main__":
    results = run_baselines()
    print(
        json.dumps(
            {
                "runs": results.to_dict(orient="records"),
                "summary": summarize_baselines(results).to_dict(orient="records"),
            },
            indent=2,
        )
    )
