"""Unit tests for the YAML config loader."""

import tempfile
from pathlib import Path

import pytest

from src.utils.config import load_config


def test_load_valid_config():
    content = "task: text-generation\nmodel: gpt2\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(content)
        f.flush()
        cfg = load_config(f.name)
    assert cfg["task"] == "text-generation"
    assert cfg["model"] == "gpt2"


def test_load_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/path.yaml")


def test_load_empty_file():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("")
        f.flush()
        cfg = load_config(f.name)
    assert cfg == {}
