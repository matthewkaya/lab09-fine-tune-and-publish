import pandas as pd
import pytest
import torch
from transformers import (
    BertTokenizerFast,
    DistilBertConfig,
    DistilBertForSequenceClassification,
)

from finetune import (
    FULL,
    HEAD_ONLY,
    MAX_LENGTH,
    load_model,
    make_loader,
    save_model,
    seed_training,
    train_model,
)
from prepare import LABEL_TO_ID

SEED = 2026


@pytest.fixture(scope="module", autouse=True)
def limit_torch_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    path = tmp_path_factory.mktemp("tokenizer") / "vocab.txt"
    path.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nalpha\nbeta\ngamma\ndelta\n")
    return BertTokenizerFast(
        vocab_file=str(path),
        model_input_names=[
            "input_ids",
            "attention_mask",
        ],
    )


@pytest.fixture
def examples():
    return pd.DataFrame(
        {"text": ["alpha", "beta", "gamma", "delta"], "label": list(LABEL_TO_ID)}
    )


def tiny_model(tokenizer, seed=SEED):
    seed_training(seed)
    config = DistilBertConfig(
        vocab_size=len(tokenizer),
        max_position_embeddings=MAX_LENGTH,
        n_layers=1,
        n_heads=2,
        dim=16,
        hidden_dim=24,
        id2label={value: label for label, value in LABEL_TO_ID.items()},
        label2id=LABEL_TO_ID,
    )
    return DistilBertForSequenceClassification(config)


def test_tokenization_truncation_padding_and_label_mapping(tokenizer, examples):
    examples.loc[0, "text"] = "alpha " * (MAX_LENGTH + 10)
    long_batch, short_batch = make_loader(examples, tokenizer, batch_size=2)
    assert long_batch["input_ids"].shape == (2, MAX_LENGTH)
    assert long_batch["attention_mask"].sum(dim=-1).tolist() == [MAX_LENGTH, 3]
    assert short_batch["input_ids"].shape == (2, 3)
    assert long_batch["labels"].tolist() == [0, 1]
    assert short_batch["labels"].tolist() == [2, 3]
    assert long_batch["input_ids"][0, -1] == tokenizer.sep_token_id


@pytest.mark.parametrize("method", [HEAD_ONLY, FULL])
def test_encoder_freezing_and_weight_updates(tokenizer, examples, method):
    model = tiny_model(tokenizer)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    train_model(model, tokenizer, examples, examples, method, SEED, epochs=1)
    for name, parameter in model.named_parameters():
        if name.startswith("distilbert.") and method == HEAD_ONLY:
            assert not parameter.requires_grad
            assert torch.equal(before[name], parameter)
        else:
            assert parameter.requires_grad
    assert not torch.equal(before["classifier.weight"], model.classifier.weight)
    embeddings = "distilbert.embeddings.word_embeddings.weight"
    assert torch.equal(before[embeddings], model.get_parameter(embeddings)) == (
        method == HEAD_ONLY
    )


def test_training_reproducibility(tokenizer, examples):
    first, second = tiny_model(tokenizer), tiny_model(tokenizer)
    args = (tokenizer, examples, examples, FULL, SEED)
    first_run = train_model(first, *args, epochs=2, batch_size=2)
    second_run = train_model(second, *args, epochs=2, batch_size=2)
    assert first_run.history == second_run.history
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_memorization_and_save_reload(tokenizer, examples, tmp_path):
    model = tiny_model(tokenizer)
    # This is a toy optimization check with deliberately repeated examples.
    result = train_model(
        model,
        tokenizer,
        examples,
        examples,
        FULL,
        SEED,
        epochs=45,
        batch_size=4,
        learning_rate=0.02,
    )
    assert result.history[-1].validation_accuracy == 1.0
    assert result.history[-1].training_loss < result.history[0].training_loss
    save_model(model, tokenizer, tmp_path)
    restored, restored_tokenizer = load_model(tmp_path)
    original_inputs = tokenizer(examples["text"].tolist(), return_tensors="pt")
    restored_inputs = restored_tokenizer(examples["text"].tolist(), return_tensors="pt")
    assert original_inputs.keys() == restored_inputs.keys()
    for key in original_inputs:
        assert torch.equal(original_inputs[key], restored_inputs[key])
    assert restored.config.label2id == LABEL_TO_ID
    with torch.inference_mode():
        torch.testing.assert_close(
            model(**original_inputs).logits,
            restored(**restored_inputs).logits,
            atol=0,
            rtol=0,
        )
