"""
Inference runner — feeds inputs to a pipeline and captures raw outputs.

Supports text, vision, audio, and multimodal inputs through the unified
Pipeline ``__call__`` interface.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Union

from transformers import Pipeline

logger = logging.getLogger(__name__)

# Type alias for the heterogeneous inputs the Pipeline API accepts.
PipelineInput = Union[str, list[str], dict[str, Any], list[dict[str, Any]]]


def run_inference(
    pipe: Pipeline,
    inputs: PipelineInput,
    **kwargs: Any,
) -> list[Any]:
    """Run inference through a HuggingFace pipeline.

    Args:
        pipe: An instantiated ``Pipeline`` (from :func:`create_pipeline`).
        inputs: Raw input(s) appropriate for the pipeline task.
            * Text tasks: a string or list of strings.
            * Chat tasks: a list of ``{"role": ..., "content": ...}`` dicts.
            * Vision tasks: image URL / file path / PIL Image.
            * Audio tasks: audio file path or numpy array.
        **kwargs: Generation / inference parameters forwarded to the
            pipeline call (e.g. ``max_new_tokens``, ``temperature``,
            ``top_k``).

    Returns:
        Raw pipeline output (typically a list of dicts).

    Example::

        results = run_inference(pipe, "Explain quantum computing in one sentence.")
    """
    logger.info("Running inference on %d input(s)…", _count_inputs(inputs))
    start = time.perf_counter()

    results = pipe(inputs, **kwargs)

    elapsed = time.perf_counter() - start
    logger.info("Inference completed in %.3f s", elapsed)

    # Normalise to a list for consistent downstream handling.
    if not isinstance(results, list):
        results = [results]

    return results


def _count_inputs(inputs: PipelineInput) -> int:
    """Return the number of individual items in *inputs*."""
    if isinstance(inputs, (list, tuple)):
        return len(inputs)
    return 1
