import numpy as np
import pytest

from baselines import METHODS, fit_baseline, run_baseline
from prepare import LABEL_TO_ID, sample_training, split_tickets

SEED = 2026


@pytest.fixture(scope="module")
def sample_and_validation():
    partitions = split_tickets()
    return sample_training(partitions["training"], 300, SEED), partitions["validation"]


def test_majority_predicts_most_frequent_training_label(sample_and_validation):
    sample, validation = sample_and_validation
    model = fit_baseline("majority", sample, SEED)
    assert model.strategy == "most_frequent"
    assert set(model.predict(validation["text"])) == {sample["label"].mode().item()}


@pytest.mark.parametrize("method", METHODS)
def test_prediction_count_labels_and_reproducibility(method, sample_and_validation):
    sample, validation = sample_and_validation
    validation_text = validation["text"]
    predictions = fit_baseline(method, sample, SEED).predict(validation_text)
    repeated = fit_baseline(method, sample, SEED).predict(validation_text)
    assert len(predictions) == len(validation)
    assert set(predictions) <= LABEL_TO_ID.keys()
    np.testing.assert_array_equal(predictions, repeated)


def test_tfidf_vocabulary_comes_from_sample_only(sample_and_validation):
    sample, validation = sample_and_validation
    model = fit_baseline("tfidf_logistic", sample, SEED)
    vectorizer = model.named_steps["tfidf"]
    analyze = vectorizer.build_analyzer()
    training_terms = {term for text in sample["text"] for term in analyze(text)}
    validation_terms = {term for text in validation["text"] for term in analyze(text)}
    assert validation_terms - training_terms
    assert set(vectorizer.vocabulary_) == training_terms
    model.predict(validation["text"])
    assert set(vectorizer.vocabulary_) == training_terms


def test_tfidf_outperforms_majority_on_validation(sample_and_validation):
    sample, validation = sample_and_validation
    majority = run_baseline("majority", sample, validation, SEED)
    tfidf = run_baseline("tfidf_logistic", sample, validation, SEED)
    for metric in ("validation_accuracy", "validation_macro_f1"):
        assert tfidf[metric] > majority[metric]
