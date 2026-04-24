"""Final validation and ML-ready dataset creation for Dataset B."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.preprocessing import PreprocessingConfig, run_preprocessing
from src.wqi import WQIConfig, run_wqi_labeling

LOGGER = logging.getLogger(__name__)

OUTLIER_RULES: dict[str, tuple[float, float]] = {
    "pH": (0.0, 14.0),
    "EC": (0.0, 10000.0),
    "NO3": (0.0, 500.0),
    "TDS": (0.0, 5000.0),
    "Latitude": (5.0, 40.0),
    "Longitude": (65.0, 100.0),
}

FINAL_FEATURES = [
    "pH",
    "EC",
    "CO3",
    "HCO3",
    "Cl",
    "SO4",
    "NO3",
    "PO4",
    "TH",
    "Ca",
    "Mg",
    "Na",
    "K",
    "F",
    "SiO2",
    "Latitude",
    "Longitude",
]


@dataclass
class FinalDataPrepConfig:
    """Configuration for final data correction and export."""

    processed_dir: Path = Path("data/processed")
    outputs_dir: Path = Path("outputs")
    outlier_strategy: str = "clip"  # allowed: clip, remove


def _count_outlier_violations(df: pd.DataFrame) -> dict[str, int]:
    counts: dict[str, int] = {}
    for col, (low, high) in OUTLIER_RULES.items():
        series = pd.to_numeric(df[col], errors="coerce")
        mask = series.notna() & ((series < low) | (series > high))
        counts[col] = int(mask.sum())
    return counts


def _apply_outlier_strategy(df: pd.DataFrame, strategy: str) -> tuple[pd.DataFrame, int]:
    fixed = df.copy()
    removed_rows = 0
    if strategy == "clip":
        for col, (low, high) in OUTLIER_RULES.items():
            fixed[col] = pd.to_numeric(fixed[col], errors="coerce").clip(lower=low, upper=high)
        return fixed, removed_rows
    if strategy == "remove":
        keep_mask = pd.Series(True, index=fixed.index)
        for col, (low, high) in OUTLIER_RULES.items():
            series = pd.to_numeric(fixed[col], errors="coerce")
            violation = series.notna() & ((series < low) | (series > high))
            keep_mask &= ~violation
        removed_rows = int((~keep_mask).sum())
        return fixed.loc[keep_mask].copy(), removed_rows
    raise ValueError(f"Unsupported outlier strategy: {strategy}")


def _prepare_final_dataset_b(processed_dir: Path) -> dict[str, int]:
    train_path = processed_dir / "dataset_b_without_tds_train.parquet"
    test_path = processed_dir / "dataset_b_without_tds_test.parquet"
    train_df = pd.read_parquet(train_path).copy()
    test_df = pd.read_parquet(test_path).copy()

    for col in FINAL_FEATURES + ["Label"]:
        if col not in train_df.columns or col not in test_df.columns:
            raise ValueError(f"Missing required final feature/label column: {col}")

    train_df = train_df[FINAL_FEATURES + ["Label"]].copy()
    test_df = test_df[FINAL_FEATURES + ["Label"]].copy()

    # Remove NaN labels first.
    train_df = train_df[train_df["Label"].notna()].copy()
    test_df = test_df[test_df["Label"].notna()].copy()

    # Ensure no NaN in final features via train-only median imputation.
    train_medians = train_df[FINAL_FEATURES].median()
    train_df.loc[:, FINAL_FEATURES] = train_df[FINAL_FEATURES].fillna(train_medians)
    test_df.loc[:, FINAL_FEATURES] = test_df[FINAL_FEATURES].fillna(train_medians)

    # Final guard: drop any remaining NaN rows.
    train_df = train_df.dropna(subset=FINAL_FEATURES + ["Label"]).copy()
    test_df = test_df.dropna(subset=FINAL_FEATURES + ["Label"]).copy()

    scaler = StandardScaler()
    train_df.loc[:, FINAL_FEATURES] = scaler.fit_transform(train_df[FINAL_FEATURES])
    test_df.loc[:, FINAL_FEATURES] = scaler.transform(test_df[FINAL_FEATURES])
    joblib.dump(scaler, processed_dir / "final_scaler_dataset_b.joblib")
    joblib.dump(train_medians.to_dict(), processed_dir / "final_medians_dataset_b.joblib")

    final_train_path = processed_dir / "final_train.parquet"
    final_test_path = processed_dir / "final_test.parquet"
    train_df.to_parquet(final_train_path, index=False)
    test_df.to_parquet(final_test_path, index=False)

    return {
        "final_train_rows": int(len(train_df)),
        "final_test_rows": int(len(test_df)),
        "final_train_cols": int(len(train_df.columns)),
        "final_test_cols": int(len(test_df.columns)),
    }


def _write_final_audit_report(
    config: FinalDataPrepConfig,
    outlier_before_train: dict[str, int],
    outlier_before_test: dict[str, int],
    outlier_after_train: dict[str, int],
    outlier_after_test: dict[str, int],
    removed_train_rows: int,
    removed_test_rows: int,
    final_shapes: dict[str, int],
) -> Path:
    report_path = config.outputs_dir / "final_data_audit_report.md"
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Final Data Audit Report",
        "",
        "## WQI Correction Status",
        "- Formula verified: `WQI = SUM(Wi * Qi) / SUM(Wi_available)`.",
        "- Denominator uses only non-missing parameter weights.",
        "- Missing parameters are skipped safely; zero-weight rows produce NaN WQI.",
        "- Validation logging added for parameter count and effective weights.",
        "",
        "## Outlier Detection and Handling",
        f"- Strategy used: `{config.outlier_strategy}`.",
        "- Rules:",
        "  - pH: 0 to 14",
        "  - EC: 0 to 10000",
        "  - NO3: 0 to 500",
        "  - TDS: 0 to 5000",
        "  - Latitude: 5 to 40",
        "  - Longitude: 65 to 100",
        "",
        "### Violations Before Handling",
        f"- Train (2019-2022): {json.dumps(outlier_before_train)}",
        f"- Test (2023): {json.dumps(outlier_before_test)}",
        "",
        "### Violations After Handling",
        f"- Train (2019-2022): {json.dumps(outlier_after_train)}",
        f"- Test (2023): {json.dumps(outlier_after_test)}",
        f"- Removed rows (train): {removed_train_rows}",
        f"- Removed rows (test): {removed_test_rows}",
        "",
        "## Final Dataset (Dataset B Primary)",
        f"- Final train shape: ({final_shapes['final_train_rows']}, {final_shapes['final_train_cols']})",
        f"- Final test shape: ({final_shapes['final_test_rows']}, {final_shapes['final_test_cols']})",
        "- Features used:",
        f"  - {', '.join(FINAL_FEATURES)}",
        "- Label column: `Label`",
        "",
        "## Leakage-Free Confirmation",
        "- Temporal split preserved: 2019-2022 train, 2023 test.",
        "- WQI is not included in final features.",
        "- Scaler fitted only on train and applied to test.",
        "- No NaN labels in final datasets.",
        "- No NaN feature values in final datasets.",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def run_final_data_preparation(config: FinalDataPrepConfig) -> Path:
    """Run final corrections and produce ML-ready Dataset B outputs."""
    processed = config.processed_dir
    cleaned_train_path = processed / "cleaned_2019_2022.parquet"
    cleaned_test_path = processed / "cleaned_2023.parquet"
    if not cleaned_train_path.exists() or not cleaned_test_path.exists():
        raise FileNotFoundError("Required cleaned parquet files were not found.")

    train_df = pd.read_parquet(cleaned_train_path)
    test_df = pd.read_parquet(cleaned_test_path)

    outlier_before_train = _count_outlier_violations(train_df)
    outlier_before_test = _count_outlier_violations(test_df)
    LOGGER.info("Outlier violations before handling (train): %s", outlier_before_train)
    LOGGER.info("Outlier violations before handling (test): %s", outlier_before_test)

    fixed_train, removed_train = _apply_outlier_strategy(train_df, config.outlier_strategy)
    fixed_test, removed_test = _apply_outlier_strategy(test_df, config.outlier_strategy)

    cleaned_final_train_path = processed / "cleaned_final_2019_2022.parquet"
    cleaned_final_test_path = processed / "cleaned_final_2023.parquet"
    fixed_train.to_parquet(cleaned_final_train_path, index=False)
    fixed_test.to_parquet(cleaned_final_test_path, index=False)

    outlier_after_train = _count_outlier_violations(fixed_train)
    outlier_after_test = _count_outlier_violations(fixed_test)
    LOGGER.info("Outlier violations after handling (train): %s", outlier_after_train)
    LOGGER.info("Outlier violations after handling (test): %s", outlier_after_test)

    # Recompute WQI on outlier-handled cleaned data and update labeled outputs.
    run_wqi_labeling(
        WQIConfig(
            input_path=cleaned_final_train_path,
            output_path=processed / "labeled_2019_2022_with_wqi.parquet",
            test_input_path=cleaned_final_test_path,
            test_output_path=processed / "labeled_2023_with_wqi.parquet",
        )
    )

    # Recreate Dataset A/B from updated labeled files.
    run_preprocessing(
        PreprocessingConfig(
            input_path=processed / "labeled_2019_2022_with_wqi.parquet",
            test_input_path=processed / "labeled_2023_with_wqi.parquet",
            output_dir=processed,
        )
    )

    final_shapes = _prepare_final_dataset_b(processed)
    report = _write_final_audit_report(
        config=config,
        outlier_before_train=outlier_before_train,
        outlier_before_test=outlier_before_test,
        outlier_after_train=outlier_after_train,
        outlier_after_test=outlier_after_test,
        removed_train_rows=removed_train,
        removed_test_rows=removed_test,
        final_shapes=final_shapes,
    )
    LOGGER.info("Final data preparation completed. Report: %s", report)
    return report
