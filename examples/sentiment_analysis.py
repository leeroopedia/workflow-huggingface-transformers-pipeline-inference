#!/usr/bin/env python3
"""Minimal sentiment-analysis example using the Pipeline API."""

from transformers import pipeline

# 1. Create a sentiment-analysis pipeline
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
)

# 2. Run inference on multiple inputs
results = classifier([
    "I loved this movie — it was absolutely wonderful!",
    "The food was bland and the service was slow.",
    "It was fine, I guess.",
])

# 3. Display results
for text, result in zip(
    [
        "I loved this movie — it was absolutely wonderful!",
        "The food was bland and the service was slow.",
        "It was fine, I guess.",
    ],
    results,
):
    print(f"{result['label']} ({result['score']:.4f})  ←  {text}")
