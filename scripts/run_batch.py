#!/usr/bin/env python3
"""
Batch inference — read prompts from a text file (one per line), run them
through the pipeline, and write results to an output file or stdout.

Usage:
    python scripts/run_batch.py \\
        --input prompts.txt \\
        --task text-generation \\
        --model openai-community/gpt2 \\
        --output results.json

    echo "Hello world" | python scripts/run_batch.py --task text-generation
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from src.pipeline.factory import create_pipeline
from src.pipeline.runner import run_inference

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
    parser.add_argument("--input", "-i", type=str, default=None,
                        help="Text file with one prompt per line (reads stdin if omitted).")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="Output JSON file (prints to stdout if omitted).")
    parser.add_argument("--task", "-t", type=str, default="text-generation")
    parser.add_argument("--model", "-m", type=str, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Number of prompts to process per batch.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Read prompts
    if args.input:
        prompts = Path(args.input).read_text().strip().splitlines()
    else:
        prompts = sys.stdin.read().strip().splitlines()

    if not prompts:
        logger.error("No prompts provided.")
        sys.exit(1)

    logger.info("Loaded %d prompt(s)", len(prompts))

    pipe = create_pipeline(args.task, args.model)

    all_results: list[dict] = []
    for start in range(0, len(prompts), args.batch_size):
        batch = prompts[start : start + args.batch_size]
        results = run_inference(pipe, batch, max_new_tokens=args.max_new_tokens)
        for prompt, result in zip(batch, results):
            all_results.append({"prompt": prompt, "result": result})

    output_str = json.dumps(all_results, indent=2, default=str, ensure_ascii=False)

    if args.output:
        Path(args.output).write_text(output_str)
        logger.info("Results written to %s", args.output)
    else:
        print(output_str)


if __name__ == "__main__":
    main()
