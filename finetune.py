"""Train DistilBERT on sampled ticket text and score validation each epoch."""

import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    DistilBertForSequenceClassification,
    PreTrainedTokenizerBase,
)

from prepare import LABEL_TO_ID

MODEL_ID = "distilbert/distilbert-base-uncased"
MODEL_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
HEAD_ONLY = "distilbert_head_only"
FULL = "distilbert_full"
LEARNING_RATES = {HEAD_ONLY: 1e-3, FULL: 2e-5}
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 3
LABEL_IDS = list(LABEL_TO_ID.values())


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    training_loss: float
    validation_accuracy: float
    validation_macro_f1: float


@dataclass(frozen=True)
class TrainingResult:
    history: list[EpochMetrics]
    training_time_seconds: float


def seed_training(seed: int) -> None:
    """Seed model initialization and dropout for deterministic CPU training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def load_pretrained(
    seed: int,
) -> tuple[DistilBertForSequenceClassification, PreTrainedTokenizerBase]:
    """Initialize a fresh classification head on the pinned pretrained encoder."""
    seed_training(seed)
    source = {"revision": MODEL_REVISION, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **source)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID,
        **source,
        use_safetensors=True,
        id2label={index: label for label, index in LABEL_TO_ID.items()},
        label2id=LABEL_TO_ID,
    )
    return model, tokenizer


def make_loader(
    frame: pd.DataFrame,
    tokenizer: PreTrainedTokenizerBase,
    *,
    batch_size: int = BATCH_SIZE,
    shuffle_seed: int | None = None,
) -> DataLoader:
    """Truncate before batching and pad to the longest sequence in each batch."""
    tokens = tokenizer(frame["text"].tolist(), truncation=True, max_length=MAX_LENGTH)
    labels = frame["label"].map(LABEL_TO_ID)
    if labels.isna().any():
        raise ValueError("Ticket data contains an unknown label")
    examples = [
        {**{key: values[index] for key, values in tokens.items()}, "labels": label}
        for index, label in enumerate(labels.tolist())
    ]
    generator = torch.Generator().manual_seed(
        0 if shuffle_seed is None else shuffle_seed
    )
    return DataLoader(
        examples,
        batch_size=batch_size,
        shuffle=shuffle_seed is not None,
        generator=generator,
        collate_fn=DataCollatorWithPadding(tokenizer),
    )


def train_model(
    model: DistilBertForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    method: str,
    seed: int,
    *,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float | None = None,
) -> TrainingResult:
    """Update the supplied model on training rows and score validation each epoch."""
    if epochs < 1:
        raise ValueError("At least one epoch is required")
    if method not in LEARNING_RATES:
        raise ValueError(f"Unknown fine-tuning method: {method}")
    if learning_rate is None:
        learning_rate = LEARNING_RATES[method]
    seed_training(seed)
    model.cpu()
    frozen = method == HEAD_ONLY
    model.distilbert.requires_grad_(not frozen)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
    )
    train_batches = make_loader(
        training, tokenizer, batch_size=batch_size, shuffle_seed=seed
    )
    validation_batches = make_loader(validation, tokenizer, batch_size=batch_size)
    targets = validation["label"].map(LABEL_TO_ID)
    history = []
    training_seconds = 0.0

    for epoch in range(1, epochs + 1):
        start = perf_counter()
        model.train()
        if frozen:
            model.distilbert.eval()
        loss_sum = 0.0
        for batch in train_batches:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch["labels"])
        training_seconds += perf_counter() - start

        model.eval()
        predictions = []
        with torch.inference_mode():
            for batch in validation_batches:
                batch.pop("labels")
                predictions.extend(model(**batch).logits.argmax(dim=-1).tolist())
        history.append(
            EpochMetrics(
                epoch=epoch,
                training_loss=loss_sum / len(training),
                validation_accuracy=float(accuracy_score(targets, predictions)),
                validation_macro_f1=float(
                    f1_score(
                        targets,
                        predictions,
                        labels=LABEL_IDS,
                        average="macro",
                        zero_division=0,
                    )
                ),
            )
        )

    return TrainingResult(history, training_seconds)


def save_model(
    model: DistilBertForSequenceClassification,
    tokenizer: PreTrainedTokenizerBase,
    directory: str | Path,
) -> None:
    """Save the fitted model and tokenizer together for local inference."""
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)


def load_model(
    directory: str | Path,
) -> tuple[DistilBertForSequenceClassification, PreTrainedTokenizerBase]:
    """Reload a saved checkpoint without network access."""
    options = {"local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(directory, **options)
    model = AutoModelForSequenceClassification.from_pretrained(
        directory, use_safetensors=True, **options
    )
    return model, tokenizer
