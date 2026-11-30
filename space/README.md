---
title: Lakeshore Ticket Sorter
sdk: gradio
sdk_version: 5.33.0
python_version: "3.12"
app_file: app.py
---

# Lakeshore Ticket Sorter

Enter a bike-share support message to predict its queue and see confidence scores
for account, bike fault, billing, and station. Confidence scores do not guarantee
prediction correctness. Vague messages and messages with multiple issues may
require human review.

Set the Space variable `MODEL` to the Hugging Face repository ID of the released
sequence-classification model. The app also supports a local checkpoint in
`model/`. Private models require an authorized Hugging Face token supplied as a
Space secret named `HF_TOKEN`.
