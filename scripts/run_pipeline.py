#!/usr/bin/env python3
"""
Run a HuggingFace Transformers pipeline end-to-end.

Usage:
    # Use defaults from config file
    python scripts/run_pipeline.py

    # Specify task, model, and prompt
    python scripts/run_pipeline.py \\
        --task text-generation \\
        --model openai-community/gpt2 \\
        --prompt "The meaning of life is"

    # Use a YAML config
    python scripts/run_pipeline.py --config config/default.yaml

    # JSON output
    python scripts/run_pipeline.py --json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Ensure the project root is importable when running as a script.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.pipeline.factory import create_pipeline
from src.pipeline.runner import run_inference
from src.pipeline.postprocessor import format_results
from src.utils.config import load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to a YAML configuration file (e.g. config/default.yaml).",
    )
    parser.add_argument(
        "--task", "-t",
        type=str,
        default=None,
        help="Pipeline task (e.g. text-generation, text-classification).",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="HuggingFace Hub model ID or local path.",
    )
    parser.add_argument(
        "--prompt", "-p",
        type=str,
        nargs="+",
        default=None,
        help="One or more input prompts. Overrides config prompts.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Device to use (e.g. "cpu", "cuda", "cuda:0", "0").',
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help='Accelerate device_map (e.g. "auto").',
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default=None,
        help='Model dtype (e.g. "float16", "bfloat16").',
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum number of new tokens to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output results as JSON.",
    )
    return parser.parse_args()


def _resolve_dtype(name: str | None):
    """Map a string dtype name to a ``torch.dtype``."""
    if name is None:
        return None
    import torch
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name!r}. Choose from {list(mapping)}")
    return mapping[name]


def main() -> None:
    args = parse_args()

    # ── Load config (YAML) if provided ───────────────────────────────────
    cfg: dict = {}
    if args.config:
        cfg = load_config(args.config)

    # ── Resolve final values: CLI > config > defaults ────────────────────
    task = args.task or cfg.get("task", "text-generation")
    model = args.model or cfg.get("model")
    device = args.device or cfg.get("device")
    device_map = args.device_map or cfg.get("device_map")
    torch_dtype = _resolve_dtype(args.dtype or cfg.get("torch_dtype"))
    trust_remote_code = cfg.get("trust_remote_code", False)

    inference_cfg = cfg.get("inference", {})
    if args.max_new_tokens is not None:
        inference_cfg["max_new_tokens"] = args.max_new_tokens
    if args.temperature is not None:
        inference_cfg["temperature"] = args.temperature

    prompts = args.prompt or cfg.get("prompts", ["Hello, world!"])

    # ── Step 1: Create pipeline ──────────────────────────────────────────
    logger.info("Step 1/3 — Creating pipeline (task=%s, model=%s)", task, model)
    pipe = create_pipeline(
        task=task,
        model=model,
        device=_parse_device(device),
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )

    # ── Step 2: Run inference ────────────────────────────────────────────
    logger.info("Step 2/3 — Running inference on %d prompt(s)", len(prompts))
    inputs = prompts if len(prompts) > 1 else prompts[0]
    results = run_inference(pipe, inputs, **inference_cfg)

    # ── Step 3: Format & display results ─────────────────────────────────
    logger.info("Step 3/3 — Formatting results")
    output = format_results(results, task, as_json=args.json)
    print("\n" + output)

    logger.info("Done.")


def _parse_device(device: str | None):
    """Coerce device string to int if it looks like a GPU ordinal."""
    if device is None:
        return None
    try:
        return int(device)
    except ValueError:
        return device


if __name__ == "__main__":
    main()
