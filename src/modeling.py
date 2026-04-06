"""Model training module for groundwater quality classification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelingConfig:
    """Configuration for model training."""

    input_dir: Path
    output_dir: Path


def run_model_training(config: ModelingConfig) -> Path:
    """Train models using temporal split and return artifacts directory."""
    # TODO: Implement RF, XGBoost, LightGBM, and Logistic Regression training.
    return config.output_dir

