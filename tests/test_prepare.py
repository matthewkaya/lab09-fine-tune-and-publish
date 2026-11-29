from itertools import combinations

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from prepare import (
    EXPERIMENT_SEEDS,
    SAMPLE_SIZES,
    label_counts,
    sample_training,
    split_tickets,
)
from tickets_data import make_tickets

SPLIT_SEEDS = (2026, 2027, 2028)
EXPECTED_LABEL_IDS = {"account": 0, "bike_fault": 1, "billing": 2, "station": 3}


@pytest.fixture(scope="module")
def original():
    return make_tickets()


@pytest.fixture(scope="module")
def training():
    return split_tickets()["training"]


@pytest.mark.parametrize("seed", SPLIT_SEEDS)
def test_split_sizes_overlap_and_coverage(original, seed):
    partitions = split_tickets(seed)
    assert {name: len(frame) for name, frame in partitions.items()} == {
        "training": 720,
        "validation": 240,
        "test": 240,
    }
    for left, right in combinations(partitions.values(), 2):
        assert set(left["ticket_id"]).isdisjoint(right["ticket_id"])

    combined = pd.concat(partitions.values()).sort_values("ticket_id")
    assert combined["ticket_id"].is_unique
    expected = original.assign(label_id=original["label"].map(EXPECTED_LABEL_IDS))
    assert_frame_equal(combined, expected)


@pytest.mark.parametrize("seed", SPLIT_SEEDS)
def test_split_stratification_and_reproducibility(original, seed):
    partitions = split_tickets(seed)
    repeated = split_tickets(seed)
    proportions = original["label"].value_counts(normalize=True)
    for name, frame in partitions.items():
        assert_frame_equal(frame, repeated[name])
        assert set(frame["label"]) == EXPECTED_LABEL_IDS.keys()
        for label, count in label_counts(frame).items():
            assert abs(count - len(frame) * proportions[label]) <= 1


@pytest.mark.parametrize("seed", EXPERIMENT_SEEDS)
@pytest.mark.parametrize("size", SAMPLE_SIZES)
def test_sampling_size_labels_membership_and_reproducibility(training, size, seed):
    sample = sample_training(training, size, seed)
    assert_frame_equal(sample, sample_training(training, size, seed))
    assert len(sample) == size
    assert sample["ticket_id"].is_unique
    assert set(sample["label"]) == EXPECTED_LABEL_IDS.keys()
    assert set(sample["ticket_id"]) <= set(training["ticket_id"])
    assert_frame_equal(sample, training.loc[sample.index])

    proportions = training["label"].value_counts(normalize=True)
    for label, count in label_counts(sample).items():
        assert abs(count - size * proportions[label]) <= 1


@pytest.mark.parametrize("seed", EXPERIMENT_SEEDS)
def test_samples_are_nested(training, seed):
    large = sample_training(training, 300, seed)
    for size in (50, 100):
        assert_frame_equal(sample_training(training, size, seed), large.iloc[:size])
