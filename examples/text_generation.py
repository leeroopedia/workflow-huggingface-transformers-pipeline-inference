#!/usr/bin/env python3
"""Minimal text-generation example using the Pipeline API."""

from transformers import pipeline

# 1. Create a text-generation pipeline (downloads the model on first run)
generator = pipeline("text-generation", model="openai-community/gpt2")

# 2. Run inference
results = generator(
    "The key to happiness is",
    max_new_tokens=60,
    do_sample=True,
    temperature=0.7,
)

# 3. Display results
for item in results:
    print(item["generated_text"])
