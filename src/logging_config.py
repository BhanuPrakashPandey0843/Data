"""Logging configuration utilities for the ML pipeline."""

from __future__ import annotations

import logging
import logging.config
from pathlib import Path

import yaml


def setup_logging(config_path: str = "configs/logging.yaml") -> None:
    """Initialize application logging from YAML config."""
    path = Path(config_path)
    if not path.exists():
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
        logging.getLogger(__name__).warning(
            "Logging config not found at %s; using basic configuration.",
            config_path,
        )
        return

    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    logging.config.dictConfig(config)

