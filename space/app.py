"""Self-contained Gradio application for locally saved or Hub-hosted models."""

import os
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

QUEUES = ("account", "bike_fault", "billing", "station")
MAX_LENGTH = 128
TITLE = "Lakeshore Ticket Sorter"
DESCRIPTION = (
    "Enter a bike-share support message to see its predicted queue and "
    "confidence scores. Confidence scores do not guarantee prediction correctness."
)


def load_classifier(source=None):
    """Load a safetensors model from a local directory or a Hub model ID."""
    source = source or os.getenv("MODEL") or Path("model")
    local = Path(source).expanduser()
    if local.is_dir():
        source = local
    if isinstance(source, Path) and not source.is_dir():
        raise FileNotFoundError(
            "Save a local model in model/ or set MODEL to a Hub ID."
        )
    options = {"local_files_only": isinstance(source, Path)}
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, use_safetensors=True, **options
    )
    model.to("cpu").eval()
    return model, tokenizer


def make_predictor(model, tokenizer):
    """Bind one loaded model to a predictor used for all requests."""
    labels = tuple(model.config.id2label[index] for index in range(len(QUEUES)))
    if model.config.num_labels != len(QUEUES) or set(labels) != set(QUEUES):
        raise ValueError("The model must define all four support queues.")

    def predict(message):
        if not message or not message.strip():
            raise gr.Error("Enter a support message before classifying.")
        inputs = tokenizer(
            message.strip(), truncation=True, max_length=MAX_LENGTH, return_tensors="pt"
        )
        with torch.inference_mode():
            scores = model(**inputs).logits[0].softmax(dim=-1).tolist()
        return dict(zip(labels, scores, strict=True))

    return predict


def create_app(predict=None):
    if predict is None:
        predict = make_predictor(*load_classifier())
    return gr.Interface(
        fn=predict,
        inputs=gr.Textbox(
            label="Support message", lines=4, placeholder="Describe the issue…"
        ),
        outputs=gr.Label(label="Predicted queue", num_top_classes=len(QUEUES)),
        title=TITLE,
        description=DESCRIPTION,
        flagging_mode="never",
        analytics_enabled=False,
    )


def main():
    create_app().launch(share=False)


if __name__ == "__main__":
    main()
