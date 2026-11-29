"""Run the validation experiment grid, saving each completed run to CSV."""

import argparse
import json
from dataclasses import asdict
from itertools import product
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import pandas as pd
import torch

from baselines import METHODS as BASELINES
from baselines import run_baseline
from finetune import (
    BATCH_SIZE,
    EPOCHS,
    HEAD_ONLY,
    LEARNING_RATES,
    MAX_LENGTH,
    MODEL_ID,
    MODEL_REVISION,
    load_pretrained,
    train_model,
)
from prepare import (
    EXPERIMENT_SEEDS,
    SAMPLE_SIZES,
    SPLIT_SEED,
    sample_training,
    split_tickets,
)

METHODS = (*BASELINES, *LEARNING_RATES)
KEY_COLUMNS = ["method", "training_size", "seed"]
EXPECTED = set(product(METHODS, SAMPLE_SIZES, EXPERIMENT_SEEDS))
BASELINE_PARAMETERS = {
    "majority": {"strategy": "most_frequent"},
    "tfidf_logistic": {
        "lowercase": True,
        "ngram_range": [1, 2],
        "min_df": 1,
        "sublinear_tf": True,
        "C": 1.0,
        "max_iter": 1000,
    },
}
RESULT_COLUMNS = [
    *KEY_COLUMNS,
    "split_seed",
    "validation_accuracy",
    "validation_macro_f1",
    "training_time_seconds",
    "run_time_seconds",
    "hyperparameters",
    "epoch_metrics",
]


def run_experiment(method, sample, validation, seed):
    start = perf_counter()
    if method in BASELINES:
        result = run_baseline(method, sample, validation, seed)
        parameters = BASELINE_PARAMETERS[method].copy()
        if method == "tfidf_logistic":
            parameters["random_state"] = seed
        history = []
    else:
        model, tokenizer = load_pretrained(seed)
        training = train_model(model, tokenizer, sample, validation, method, seed)
        final = training.history[-1]
        result = {
            "method": method,
            "training_size": len(sample),
            "seed": seed,
            "validation_accuracy": final.validation_accuracy,
            "validation_macro_f1": final.validation_macro_f1,
            "training_time_seconds": training.training_time_seconds,
        }
        parameters = {
            "model": MODEL_ID,
            "revision": MODEL_REVISION,
            "encoder_frozen": method == HEAD_ONLY,
            "max_length": MAX_LENGTH,
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "optimizer": "AdamW",
            "learning_rate": LEARNING_RATES[method],
            "cpu_threads": torch.get_num_threads(),
        }
        history = [asdict(epoch) for epoch in training.history]
    return {
        **result,
        "split_seed": SPLIT_SEED,
        "run_time_seconds": perf_counter() - start,
        "hyperparameters": json.dumps(parameters, sort_keys=True),
        "epoch_metrics": json.dumps(history),
    }


def load_results(path):
    if not path.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    results = pd.read_csv(path, float_precision="round_trip")
    keys = set(results[KEY_COLUMNS].itertuples(index=False, name=None))
    if (
        list(results.columns) != RESULT_COLUMNS
        or len(keys) != len(results)
        or not keys <= EXPECTED
        or not results["split_seed"].eq(SPLIT_SEED).all()
        or results.isna().any().any()
    ):
        raise ValueError(f"Unexpected or incomplete experiment rows in {path}")
    return results


def save_results(results, path):
    """Atomically replace the CSV so an interrupted write leaves prior rows intact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as output:
        temporary = Path(output.name)
        try:
            results.to_csv(output, index=False)
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def plot_learning_curve(results, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    summary = results.groupby(["method", "training_size"])["validation_accuracy"].agg(
        ["mean", "min", "max"]
    )
    figure, axis = plt.subplots(figsize=(8, 5), layout="constrained")
    for method, label in zip(
        METHODS,
        ["Majority", "TF-IDF + logistic", "DistilBERT head-only", "DistilBERT full"],
        strict=True,
    ):
        curve = summary.loc[method]
        axis.errorbar(
            curve.index,
            curve["mean"],
            yerr=[curve["mean"] - curve["min"], curve["max"] - curve["mean"]],
            marker="o",
            capsize=4,
            label=label,
        )
    axis.set(
        title="Validation learning curves",
        xlabel="Training records",
        ylabel="Validation accuracy",
        xticks=SAMPLE_SIZES,
        ylim=(0, 1),
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run_grid(directory, *, benchmark=False):
    path = directory / "results.csv"
    results = load_results(path)
    completed = set(results[KEY_COLUMNS].itertuples(index=False, name=None))
    partitions = split_tickets(SPLIT_SEED)
    training, validation = partitions["training"], partitions["validation"]
    sizes = SAMPLE_SIZES[:1] if benchmark else SAMPLE_SIZES
    seeds = EXPERIMENT_SEEDS[:1] if benchmark else EXPERIMENT_SEEDS
    methods = LEARNING_RATES if benchmark else METHODS
    for size, seed in product(sizes, seeds):
        sample = sample_training(training, size, seed)
        for method in methods:
            if (method, size, seed) in completed:
                continue
            row = run_experiment(method, sample, validation, seed)
            results.loc[len(results)] = row
            save_results(results, path)
            print(
                f"{len(results)}/{len(EXPECTED)} {method} size={size} seed={seed} "
                f"accuracy={row['validation_accuracy']:.4f} "
                f"macro F1={row['validation_macro_f1']:.4f} "
                f"run={row['run_time_seconds']:.1f}s",
                flush=True,
            )
    if benchmark:
        timings = results[
            results["method"].isin(LEARNING_RATES)
            & results["training_size"].eq(sizes[0])
            & results["seed"].eq(seeds[0])
        ]
        print(
            timings[["method", "training_time_seconds", "run_time_seconds"]].to_string(
                index=False
            )
        )
        # Scale even the fixed setup and validation time by the batch count.
        scale = sum(ceil(size / BATCH_SIZE) for size in SAMPLE_SIZES)
        estimate = (
            timings["run_time_seconds"].sum()
            * len(EXPERIMENT_SEEDS)
            * scale
            / ceil(sizes[0] / BATCH_SIZE)
        )
        print(
            f"Estimated full grid with 25% margin: {1.25 * estimate / 3600:.2f} hours"
        )
    elif len(results) == len(EXPECTED):
        plot_learning_curve(results, directory / "learning_curve.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    run_grid(args.reports_dir, benchmark=args.benchmark)
