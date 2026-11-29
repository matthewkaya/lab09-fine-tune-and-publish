"""Split the synthetic tickets and audit stratified training samples."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from tickets_data import make_tickets

LABEL_TO_ID = {"account": 0, "bike_fault": 1, "billing": 2, "station": 3}
SPLIT_SEED = 2026
SAMPLE_SIZES = (50, 100, 300)
EXPERIMENT_SEEDS = (2026, 2027, 2028)


def split_tickets(seed: int = SPLIT_SEED) -> dict[str, pd.DataFrame]:
    """Generate and split the default tickets. Keep ticket_id for auditing only."""
    tickets = make_tickets()
    tickets["label_id"] = tickets["label"].map(LABEL_TO_ID)
    training, holdout = train_test_split(
        tickets, test_size=0.4, random_state=seed, stratify=tickets["label_id"]
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, random_state=seed, stratify=holdout["label_id"]
    )
    return {"training": training, "validation": validation, "test": test}


def sample_training(training: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """Select a stratified prefix of a seeded order over the training rows."""
    if not len(LABEL_TO_ID) <= size <= len(training):
        raise ValueError("Sample size must allow all labels and fit the training set")

    labels = training["label"].to_numpy()
    if set(labels) != LABEL_TO_ID.keys():
        raise ValueError("Training data must contain exactly the four known labels")

    rng = np.random.default_rng(seed)
    pools = {
        label: rng.permutation(np.flatnonzero(labels == label)) for label in LABEL_TO_ID
    }
    # Start with one row per label. Each subsequent slot goes to the label
    # furthest below its proportional target, with ties in label ID order.
    used = dict.fromkeys(pools, 1)
    positions = [pool[0] for pool in pools.values()]
    for total in range(len(positions) + 1, size + 1):
        label = max(
            (label for label, pool in pools.items() if used[label] < len(pool)),
            key=lambda label: total * len(pools[label]) - used[label] * len(training),
        )
        positions.append(pools[label][used[label]])
        used[label] += 1

    return training.iloc[positions].copy()


def label_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame["label"].value_counts()
    return {label: int(counts.get(label, 0)) for label in LABEL_TO_ID}


def conflicting_text_count(frame: pd.DataFrame) -> int:
    return int(frame.groupby("text")["label"].nunique().gt(1).sum())


def diagnostics(partitions: dict[str, pd.DataFrame]) -> dict:
    """Summarize the split and all experiment samples without changing the data."""
    training = partitions["training"]
    samples = []
    for seed in EXPERIMENT_SEEDS:
        for size in SAMPLE_SIZES:
            sample = sample_training(training, size, seed)
            samples.append(
                {"seed": seed, "size": len(sample), "labels": label_counts(sample)}
            )
    return {
        "partitions": {
            name: {
                "size": len(frame),
                "labels": label_counts(frame),
                "conflicting_texts": conflicting_text_count(frame),
            }
            for name, frame in partitions.items()
        },
        "overlap": {
            f"{left}/{right}": {
                "ticket_ids": len(set(a["ticket_id"]) & set(b["ticket_id"])),
                "exact_texts": len(set(a["text"]) & set(b["text"])),
            }
            for (left, a), (right, b) in combinations(partitions.items(), 2)
        },
        "dataset_conflicting_texts": conflicting_text_count(
            pd.concat(partitions.values())
        ),
        "samples": samples,
    }


if __name__ == "__main__":
    print(json.dumps(diagnostics(split_tickets()), indent=2))
