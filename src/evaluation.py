"""Evaluation module for classification, regression, and explainability."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvaluationConfig:
    """Configuration for model evaluation."""

    model_dir: Path
    test_data_dir: Path
    output_dir: Path


def run_evaluation(config: EvaluationConfig) -> Path:
    """Evaluate models and save metrics/plots."""
    # TODO: Implement Accuracy, F1, RMSE, spatial comparison, and SHAP analysis.
    return config.output_dir

