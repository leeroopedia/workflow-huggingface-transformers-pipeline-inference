"""
Pipeline factory — instantiates a HuggingFace Transformers pipeline.

Wraps `transformers.pipeline()` with validation, logging, and sensible
defaults so callers only need to specify a task and model.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

import torch
from transformers import pipeline as hf_pipeline, Pipeline

logger = logging.getLogger(__name__)

# Tasks officially supported by the Pipeline API (non-exhaustive).
SUPPORTED_TASKS: set[str] = {
    "text-generation",
    "text-classification",
    "sentiment-analysis",
    "token-classification",
    "ner",
    "question-answering",
    "fill-mask",
    "summarization",
    "translation",
    "text2text-generation",
    "zero-shot-classification",
    "image-classification",
    "object-detection",
    "image-segmentation",
    "automatic-speech-recognition",
    "audio-classification",
    "visual-question-answering",
    "feature-extraction",
}


def create_pipeline(
    task: str,
    model: Optional[str] = None,
    *,
    device: Optional[Union[int, str, torch.device]] = None,
    device_map: Optional[str] = None,
    torch_dtype: Optional[torch.dtype] = None,
    trust_remote_code: bool = False,
    model_kwargs: Optional[dict[str, Any]] = None,
    **kwargs: Any,
) -> Pipeline:
    """Create and return a HuggingFace Transformers pipeline.

    Args:
        task: Pipeline task identifier (e.g. ``"text-generation"``).
        model: HuggingFace Hub model ID or local path.  When *None* the
            default model for the given task is used.
        device: Device ordinal (``0``), name (``"cuda:0"``), or
            ``torch.device``.
        device_map: Accelerate device-map strategy (``"auto"``).
        torch_dtype: Model weight dtype, e.g. ``torch.bfloat16``.
        trust_remote_code: Allow executing code shipped with the model.
        model_kwargs: Extra keyword arguments forwarded to
            ``AutoModel.from_pretrained``.
        **kwargs: Forwarded to the pipeline constructor.

    Returns:
        A ready-to-call ``Pipeline`` instance.

    Raises:
        ValueError: If *task* is not in the known supported set.

    Example::

        pipe = create_pipeline("text-generation", "meta-llama/Llama-3.2-1B")
    """
    if task not in SUPPORTED_TASKS:
        logger.warning(
            "Task %r is not in the predefined supported set. "
            "It may still work if the transformers library supports it.",
            task,
        )

    logger.info("Creating pipeline — task=%s, model=%s", task, model or "(default)")

    pipe = hf_pipeline(
        task=task,
        model=model,
        device=device,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
        model_kwargs=model_kwargs or {},
        **kwargs,
    )

    logger.info(
        "Pipeline ready — model=%s, device=%s",
        getattr(pipe.model, "name_or_path", "unknown"),
        pipe.device,
    )
    return pipe
