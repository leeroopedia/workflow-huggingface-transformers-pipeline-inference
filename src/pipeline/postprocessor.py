"""
Result postprocessing — transforms raw pipeline outputs into user-friendly
formats suitable for display, logging, or downstream consumption.
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def format_results(
    results: list[Any],
    task: str,
    *,
    as_json: bool = False,
    pretty: bool = True,
) -> str:
    """Format raw pipeline outputs into a human-readable string.

    Args:
        results: Raw output from :func:`run_inference`.
        task: The pipeline task name (used to select formatting logic).
        as_json: When ``True`` return a JSON string instead of plain text.
        pretty: Pretty-print JSON output (only when *as_json* is ``True``).

    Returns:
        Formatted string representation of the results.
    """
    if as_json:
        indent = 2 if pretty else None
        return json.dumps(results, indent=indent, default=str, ensure_ascii=False)

    formatter = _FORMATTERS.get(task, _format_generic)
    return formatter(results)


# ---------------------------------------------------------------------------
# Task-specific formatters
# ---------------------------------------------------------------------------

def _format_text_generation(results: list[Any]) -> str:
    lines: list[str] = []
    for idx, item in enumerate(results):
        if isinstance(item, list):
            # Multiple sequences per input.
            for seq_idx, seq in enumerate(item):
                text = seq.get("generated_text", str(seq))
                lines.append(f"[Input {idx + 1} / Sequence {seq_idx + 1}]\n{text}")
        elif isinstance(item, dict):
            text = item.get("generated_text", str(item))
            lines.append(f"[Result {idx + 1}]\n{text}")
        else:
            lines.append(f"[Result {idx + 1}]\n{item}")
    return "\n\n".join(lines)


def _format_classification(results: list[Any]) -> str:
    lines: list[str] = []
    for idx, item in enumerate(results):
        if isinstance(item, list):
            for entry in item:
                label = entry.get("label", "?")
                score = entry.get("score", 0.0)
                lines.append(f"[{idx + 1}] {label}: {score:.4f}")
        elif isinstance(item, dict):
            label = item.get("label", "?")
            score = item.get("score", 0.0)
            lines.append(f"[{idx + 1}] {label}: {score:.4f}")
    return "\n".join(lines)


def _format_qa(results: list[Any]) -> str:
    lines: list[str] = []
    for idx, item in enumerate(results):
        if isinstance(item, dict):
            answer = item.get("answer", "N/A")
            score = item.get("score", 0.0)
            lines.append(f"[{idx + 1}] Answer: {answer} (score: {score:.4f})")
    return "\n".join(lines)


def _format_asr(results: list[Any]) -> str:
    lines: list[str] = []
    for idx, item in enumerate(results):
        if isinstance(item, dict):
            text = item.get("text", str(item))
            lines.append(f"[{idx + 1}] {text}")
    return "\n".join(lines)


def _format_generic(results: list[Any]) -> str:
    lines: list[str] = []
    for idx, item in enumerate(results):
        lines.append(f"[{idx + 1}] {item}")
    return "\n".join(lines)


_FORMATTERS: dict[str, Any] = {
    "text-generation": _format_text_generation,
    "text-classification": _format_classification,
    "sentiment-analysis": _format_classification,
    "zero-shot-classification": _format_classification,
    "question-answering": _format_qa,
    "automatic-speech-recognition": _format_asr,
}
