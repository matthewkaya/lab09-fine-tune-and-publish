from types import SimpleNamespace

import gradio as gr
import pytest
import torch

from share import REQUIRED_SECTIONS, render_model_card, validate_model_card
from space.app import QUEUES, create_app, make_predictor


@pytest.fixture
def predictor():
    class Classifier:
        config = SimpleNamespace(num_labels=4, id2label=dict(enumerate(QUEUES)))

        def __call__(self, input_ids):
            assert torch.is_inference_mode_enabled()
            assert input_ids.shape == (1, 3)
            return SimpleNamespace(logits=torch.tensor([[0.1, 0.3, 2.3, -1.1]]))

    def tokenize(text, *, truncation, max_length, return_tensors):
        assert text == "I was charged twice."
        assert truncation and max_length == 128 and return_tensors == "pt"
        return {"input_ids": torch.ones((1, 3), dtype=torch.long)}

    return make_predictor(Classifier(), tokenize)


def test_application_outputs_all_probabilities(predictor):
    scores = predictor("  I was charged twice.\n")
    assert tuple(scores) == QUEUES
    assert max(scores, key=scores.get) == "billing"
    assert all(0 <= value <= 1 for value in scores.values())
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-6)
    app = create_app(predictor)
    assert app.title == "Lakeshore Ticket Sorter"
    assert app.output_components[0].num_top_classes == len(QUEUES)


@pytest.mark.parametrize("message", ["", "   \n\t"])
def test_empty_input(predictor, message):
    with pytest.raises(gr.Error, match="Enter a support message"):
        predictor(message)


def test_model_card_required_sections():
    params = {
        "model": "distilbert/distilbert-base-uncased",
        "revision": "example",
        "epochs": 3,
        "learning_rate": 2e-5,
        "batch_size": 16,
        "max_length": 128,
    }
    methods = ("majority", "tfidf_logistic", "distilbert_full")
    selection = {
        "hyperparameters": params,
        "training_size": 300,
        "seed": 2026,
        "validation_accuracy": 0.9,
        "mean_validation_accuracy": 0.9,
        "min_validation_accuracy": 0.85,
        "max_validation_accuracy": 0.95,
    }
    report = {
        "selection": {"split_seed": 2026, "models": dict.fromkeys(methods, selection)},
        "test_records": 240,
        "test": dict.fromkeys(methods, {"accuracy": 0.9, "macro_f1": 0.8}),
        "diagnostics": {
            "distinct_text_overlap": {"training_validation": 45, "training_test": 53},
            "distinct_texts_with_conflicting_labels": 28,
        },
        "student_messages": {"status": "pending"},
    }
    card = render_model_card(report)
    validate_model_card(card)
    with pytest.raises(ValueError, match="metadata"):
        validate_model_card(card.replace("license: apache-2.0", "license: mit"))
    for section in REQUIRED_SECTIONS:
        incomplete = card.replace(f"## {section}\n", f"### {section}\n")
        with pytest.raises(ValueError, match=section):
            validate_model_card(incomplete)
