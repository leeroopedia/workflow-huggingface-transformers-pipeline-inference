"""
Model and tokenizer loader — a lower-level alternative to the pipeline
factory for users who need fine-grained control over model / tokenizer
instantiation before creating a pipeline.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Union

import torch
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

logger = logging.getLogger(__name__)

_TASK_MODEL_CLS: dict[str, type] = {
    "text-generation": AutoModelForCausalLM,
    "text-classification": AutoModelForSequenceClassification,
    "sentiment-analysis": AutoModelForSequenceClassification,
}


def load_model_and_tokenizer(
    model_name: str,
    task: str = "text-generation",
    *,
    device_map: Optional[str] = None,
    torch_dtype: Optional[torch.dtype] = None,
    trust_remote_code: bool = False,
    model_kwargs: Optional[dict[str, Any]] = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a model and its tokenizer from the HuggingFace Hub.

    This is useful when you want to inspect or modify the model before
    wrapping it in a pipeline.

    Args:
        model_name: HuggingFace Hub ID or local path.
        task: Target task — used to select the appropriate Auto class.
        device_map: Accelerate device map strategy.
        torch_dtype: Weight dtype (e.g. ``torch.bfloat16``).
        trust_remote_code: Whether to trust remote code.
        model_kwargs: Extra kwargs forwarded to ``from_pretrained``.

    Returns:
        A ``(model, tokenizer)`` tuple.
    """
    extra = model_kwargs or {}

    auto_cls = _TASK_MODEL_CLS.get(task, AutoModel)
    logger.info("Loading model %s with %s", model_name, auto_cls.__name__)

    model = auto_cls.from_pretrained(
        model_name,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
        **extra,
    )

    logger.info("Loading tokenizer for %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=trust_remote_code,
    )

    return model, tokenizer
