"""Water Quality Index (WQI) computation and label generation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

# BIS thresholds (Si)
BIS_STANDARDS: dict[str, float] = {
    "pH": 8.5,
    "TDS": 500.0,
    "NO3": 45.0,
    "F": 1.0,
    "Cl": 250.0,
    "SO4": 200.0,
    "TH": 200.0,
}

# CPCB-inspired relative importance weights (Wi)
CPCB_WEIGHTS: dict[str, float] = {
    "pH": 0.11,
    "TDS": 0.17,
    "NO3": 0.18,
    "F": 0.20,
    "Cl": 0.10,
    "SO4": 0.10,
    "TH": 0.14,
}


@dataclass
class WQIConfig:
    """Configuration for WQI and class-label generation."""

    input_path: Path
    output_path: Path
    test_input_path: Path | None = None
    test_output_path: Path | None = None


def _compute_row_wqi(row: pd.Series) -> float:
    weighted_sum = 0.0
    weight_sum = 0.0

    for parameter, standard in BIS_STANDARDS.items():
        value = row.get(parameter, np.nan)
        if pd.isna(value):
            continue

        qi = (float(value) / float(standard)) * 100.0
        weight = CPCB_WEIGHTS[parameter]
        weighted_sum += qi * weight
        weight_sum += weight

    if weight_sum == 0:
        return np.nan
    return weighted_sum / weight_sum


def _classify_wqi(wqi: float) -> float:
    if pd.isna(wqi):
        return np.nan
    if wqi < 50:
        return 2.0  # Safe
    if wqi <= 100:
        return 1.0  # Permissible
    return 0.0  # Unsafe


def _label_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for parameter in BIS_STANDARDS:
        if parameter not in df.columns:
            df[parameter] = np.nan
    df["WQI"] = df.apply(_compute_row_wqi, axis=1)
    df["Label"] = df["WQI"].map(_classify_wqi)
    return df


def run_wqi_labeling(config: WQIConfig) -> Path:
    """Compute WQI on raw values and generate classification labels."""
    if not config.input_path.exists():
        raise FileNotFoundError(f"Input file not found: {config.input_path}")

    train_df = pd.read_parquet(config.input_path)
    labeled_train = _label_dataframe(train_df)
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    labeled_train.to_parquet(config.output_path, index=False)
    LOGGER.info("WQI labeling complete for train data: %s", config.output_path)

    if config.test_input_path is not None:
        if not config.test_input_path.exists():
            raise FileNotFoundError(f"Test input file not found: {config.test_input_path}")
        test_output = (
            config.test_output_path
            if config.test_output_path is not None
            else config.output_path.parent / "labeled_2023_with_wqi.parquet"
        )
        test_df = pd.read_parquet(config.test_input_path)
        labeled_test = _label_dataframe(test_df)
        test_output.parent.mkdir(parents=True, exist_ok=True)
        labeled_test.to_parquet(test_output, index=False)
        LOGGER.info("WQI labeling complete for test data: %s", test_output)

    return config.output_path

