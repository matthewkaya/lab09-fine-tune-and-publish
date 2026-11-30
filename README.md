# Lakeshore Ticket Sorter: fine-tuning against a baseline

[Public Hugging Face model](https://huggingface.co/mmatthewkaya/lakeshore-ticket-sorter)

[Public Gradio Space](https://huggingface.co/spaces/mmatthewkaya/lakeshore-ticket-sorter-demo)

## What it does

Lakeshore Ticket Sorter routes English bike-share support messages to
`account`, `bike_fault`, `billing`, or `station`. The Gradio interface shows
a predicted queue and confidence scores for all four categories.

## How to run it

From the project root, create and activate the pinned Python 3.12 environment.
The PyTorch dependency uses the CPU wheel index.

```bash
conda env create --file environment.yml
conda activate lab09-fine-tune-and-publish
```

To create `model/` in a fresh clone, download the exact published checkpoint
used for the 40-message evaluation. Then start the local demo.

```bash
huggingface-cli download mmatthewkaya/lakeshore-ticket-sorter \
  --revision fea02c12bd9859c08d67d67866835d5e7d62675e \
  --local-dir model
python app.py
```

The downloaded directory contains the weights, tokenizer, configuration, model
card, and license. Set `MODEL` to the Hub ID to load the public checkpoint
directly.

```bash
MODEL=mmatthewkaya/lakeshore-ticket-sorter python app.py
```

A local checkpoint directory also works in `MODEL`.

Run `python prepare.py` to display the split and sampling diagnostics. To
reproduce the validation experiments, cache the pinned base checkpoint and run
the grid in a new temporary directory.

```bash
huggingface-cli download distilbert/distilbert-base-uncased \
  --revision 12040accade4e8a0f71eabdb258fecc2e7e948be \
  --include config.json model.safetensors tokenizer.json tokenizer_config.json vocab.txt
validation_dir="$(mktemp -d)"
python run_experiments.py --reports-dir "$validation_dir"
```

## Data and split

The instructor-provided `tickets_data.py` generated 1,200 synthetic tickets.
A fixed 60/20/20 row-level stratified split with seed 2026 yielded 720 training,
240 validation, and 240 test records. The training subsets of 50, 100, and 300
records were stratified and nested within each of the experiment seeds
2026, 2027, and 2028. Methods shared the same subsets and validation records.
Only message text was used as a feature.

## Methods

- Majority class with `DummyClassifier(strategy="most_frequent")`.
- TF-IDF with lowercasing, unigrams and bigrams, `min_df=1`, and sublinear
  term frequency, followed by logistic regression with `C=1.0` and
  `max_iter=1000`.
- DistilBERT head-only and full fine-tuning, using three epochs, batch size 16,
  dynamic padding, and a 128-token limit. AdamW used weight decay 0.01 and
  constant learning rates of `1e-3` for head-only and `2e-5` for full
  fine-tuning. No scheduler, warmup, or gradient clipping was used.

## Results

Validation accuracy is summarized over three seeds per method and size.
Individual runs and per-epoch metrics are in [results.csv](reports/results.csv).

| Method | Training size | Mean validation accuracy | Min–max validation accuracy |
|---|---:|---:|---:|
| Majority | 50 | 0.2917 | 0.2917–0.2917 |
| Majority | 100 | 0.2917 | 0.2917–0.2917 |
| Majority | 300 | 0.2917 | 0.2917–0.2917 |
| TF-IDF + logistic regression | 50 | 0.6458 | 0.5958–0.6833 |
| TF-IDF + logistic regression | 100 | 0.7458 | 0.7333–0.7542 |
| TF-IDF + logistic regression | 300 | 0.8694 | 0.8458–0.8875 |
| DistilBERT head-only | 50 | 0.4861 | 0.4333–0.5500 |
| DistilBERT head-only | 100 | 0.6486 | 0.5917–0.7292 |
| DistilBERT head-only | 300 | 0.7444 | 0.7292–0.7542 |
| DistilBERT full | 50 | 0.4028 | 0.3333–0.5375 |
| DistilBERT full | 100 | 0.5181 | 0.3708–0.6333 |
| DistilBERT full | 300 | 0.9097 | 0.9000–0.9250 |

![Validation learning curve with min–max ranges](reports/learning_curve.png)

The final choices were locked before test evaluation. Each model below used
300 training records and the prespecified seed 2026. These are single-run test
scores, separate from the validation averages above.

| Method | Test accuracy | Test macro F1 |
|---|---:|---:|
| Majority | 0.2875 | 0.1117 |
| TF-IDF + logistic regression | 0.8500 | 0.8496 |
| DistilBERT full | 0.8875 | 0.8924 |

![Confusion matrices for the three locked test runs](reports/confusion_matrix.png)

See [selection.json](reports/selection.json) and [final.json](reports/final.json)
for the locked hyperparameters, replayed validation scores, and per-class test
metrics.

## Your own 40 messages

I wrote 40 support messages, ten per queue, and held them out from training
and model selection. The published model classified **38/40 correctly
(95.00% accuracy)** with a macro F1 of **0.9500**. It routed one bike fault to
station and one station message to bike fault.
[Messages](data/own_messages.csv) · [Evaluation results](reports/own_messages.json)

## Publishing

The public model includes safetensors weights, tokenizer files, and the upstream
Apache 2.0 license. The Gradio Space runs on free CPU Basic hardware.

## Tests

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## Limitations

Exact texts and template variants can cross the row-level split. The training
partition shared 45 distinct exact texts with validation and 53 with test.
There were 28 distinct texts with conflicting labels. Vague and mixed-topic
messages can be hard to route from text alone. Results on synthetic messages
do not establish performance on production support traffic.
