"""
YAML configuration loader.

Reads a YAML config file and returns a plain dictionary.  Values from the
config can be overridden at the CLI level (see scripts/run_pipeline.py).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If *path* does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r") as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}

    logger.info("Loaded config from %s (%d keys)", path, len(data))
    return data
