"""Unit tests for the result postprocessor (no model download required)."""

import json

from src.pipeline.postprocessor import format_results


def test_format_text_generation_single():
    results = [{"generated_text": "Hello world"}]
    output = format_results(results, "text-generation")
    assert "Hello world" in output


def test_format_text_generation_multiple():
    results = [
        [{"generated_text": "first"}, {"generated_text": "second"}],
    ]
    output = format_results(results, "text-generation")
    assert "first" in output
    assert "second" in output


def test_format_classification():
    results = [{"label": "POSITIVE", "score": 0.9987}]
    output = format_results(results, "text-classification")
    assert "POSITIVE" in output
    assert "0.9987" in output


def test_format_qa():
    results = [{"answer": "Paris", "score": 0.95}]
    output = format_results(results, "question-answering")
    assert "Paris" in output


def test_format_asr():
    results = [{"text": "Hello there"}]
    output = format_results(results, "automatic-speech-recognition")
    assert "Hello there" in output


def test_format_json():
    results = [{"generated_text": "Hi"}]
    output = format_results(results, "text-generation", as_json=True)
    parsed = json.loads(output)
    assert parsed[0]["generated_text"] == "Hi"


def test_format_generic_unknown_task():
    results = [{"foo": "bar"}]
    output = format_results(results, "unknown-task")
    assert "foo" in output
