"""Preprocessing for ML with strict temporal leakage prevention."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)

ID_COLUMNS = ["Well_ID", "State", "District", "Year"]
TARGET_COLUMN = "Label"
DROP_COLUMNS = ["WQI"]


@dataclass
class PreprocessingConfig:
    """Configuration for ML preprocessing stage."""

    input_path: Path
    output_dir: Path
    test_input_path: Path | None = None
    train_years: tuple[int, ...] = (2019, 2020, 2021, 2022)
    test_year: int = 2023


def _safe_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _feature_columns(df: pd.DataFrame, include_tds: bool) -> list[str]:
    exclude = set(ID_COLUMNS + [TARGET_COLUMN] + DROP_COLUMNS)
    if not include_tds:
        exclude.add("TDS")
    return [c for c in df.columns if c not in exclude]


def _build_imputation_plan(train_df: pd.DataFrame, features: list[str]) -> dict[str, list[str]]:
    missing_ratio = train_df[features].isna().mean()
    median_cols = [c for c in features if missing_ratio[c] < 0.05]
    knn_cols = [c for c in features if 0.05 <= missing_ratio[c] <= 0.20]
    keep_cols = [c for c in features if missing_ratio[c] > 0.20]
    return {"median": median_cols, "knn": knn_cols, "keep": keep_cols}


def _apply_imputation_and_scaling(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features: list[str],
    output_dir: Path,
    suffix: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    plan = _build_imputation_plan(train_df, features)
    LOGGER.info(
        "Imputation plan (%s): median=%d, knn=%d, keep_nan=%d",
        suffix,
        len(plan["median"]),
        len(plan["knn"]),
        len(plan["keep"]),
    )
    if plan["keep"]:
        LOGGER.warning(
            "Columns with >20%% missing are kept as NaN (%s): %s",
            suffix,
            plan["keep"],
        )

    X_train = train_df[features].copy()
    X_test = test_df[features].copy()

    if plan["median"]:
        medians = X_train[plan["median"]].median()
        X_train.loc[:, plan["median"]] = X_train[plan["median"]].fillna(medians)
        X_test.loc[:, plan["median"]] = X_test[plan["median"]].fillna(medians)
        joblib.dump(medians.to_dict(), output_dir / f"median_values_{suffix}.joblib")

    if plan["knn"] and len(X_train) > 0 and len(X_test) > 0:
        knn = KNNImputer(n_neighbors=5, weights="distance")
        X_train_knn = knn.fit_transform(X_train[plan["knn"]])
        X_test_knn = knn.transform(X_test[plan["knn"]])
        X_train.loc[:, plan["knn"]] = X_train_knn
        X_test.loc[:, plan["knn"]] = X_test_knn
        joblib.dump(knn, output_dir / f"knn_imputer_{suffix}.joblib")
    elif plan["knn"]:
        LOGGER.warning(
            "Skipping KNN imputation for %s due to empty train/test split (train=%d, test=%d).",
            suffix,
            len(X_train),
            len(X_test),
        )

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    scaled_cols = [c for c in features if c not in plan["keep"]]
    if len(X_train) > 0:
        X_train_scaled.loc[:, scaled_cols] = scaler.fit_transform(X_train[scaled_cols])
    if len(X_test) > 0 and len(X_train) > 0:
        X_test_scaled.loc[:, scaled_cols] = scaler.transform(X_test[scaled_cols])
    joblib.dump(scaler, output_dir / f"scaler_{suffix}.joblib")

    with (output_dir / f"preprocessing_plan_{suffix}.json").open("w", encoding="utf-8") as fp:
        json.dump(plan, fp, indent=2)

    return X_train_scaled, X_test_scaled


def _prepare_dataset(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    include_tds: bool,
    output_dir: Path,
    suffix: str,
) -> tuple[Path, Path]:
    features = _feature_columns(train_df, include_tds=include_tds)
    train_df = _safe_numeric(train_df, features + [TARGET_COLUMN])
    test_df = _safe_numeric(test_df, features + [TARGET_COLUMN])

    X_train_scaled, X_test_scaled = _apply_imputation_and_scaling(
        train_df=train_df,
        test_df=test_df,
        features=features,
        output_dir=output_dir,
        suffix=suffix,
    )

    y_train = train_df[TARGET_COLUMN].astype("Int64")
    y_test = test_df[TARGET_COLUMN].astype("Int64")

    train_out = X_train_scaled.copy()
    train_out[TARGET_COLUMN] = y_train
    test_out = X_test_scaled.copy()
    test_out[TARGET_COLUMN] = y_test

    train_path = output_dir / f"{suffix}_train.parquet"
    test_path = output_dir / f"{suffix}_test.parquet"
    train_out.to_parquet(train_path, index=False)
    test_out.to_parquet(test_path, index=False)

    return train_path, test_path


def run_preprocessing(config: PreprocessingConfig) -> tuple[Path, Path]:
    """Create Dataset A/B with leakage-safe imputation and scaling."""
    if not config.input_path.exists():
        raise FileNotFoundError(f"Labeled input not found: {config.input_path}")

    df_train = pd.read_parquet(config.input_path)
    if config.test_input_path and config.test_input_path.exists():
        df_test = pd.read_parquet(config.test_input_path)
    else:
        df_test = df_train[df_train["Year"] == config.test_year].copy()
        df_train = df_train[df_train["Year"].isin(config.train_years)].copy()

    config.output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Train rows: %d | Test rows: %d", len(df_train), len(df_test))

    # Dataset A: keep only rows where TDS is available.
    dataset_a_train = df_train[df_train["TDS"].notna()].copy()
    dataset_a_test = df_test[df_test["TDS"].notna()].copy()
    if dataset_a_test.empty:
        LOGGER.warning(
            "Dataset A test split is empty because TDS is unavailable in test year data."
        )
    dataset_a_train_path, dataset_a_test_path = _prepare_dataset(
        train_df=dataset_a_train,
        test_df=dataset_a_test,
        include_tds=True,
        output_dir=config.output_dir,
        suffix="dataset_a_with_tds",
    )

    # Dataset B: remove TDS feature and keep all rows.
    dataset_b_train_path, dataset_b_test_path = _prepare_dataset(
        train_df=df_train,
        test_df=df_test,
        include_tds=False,
        output_dir=config.output_dir,
        suffix="dataset_b_without_tds",
    )

    LOGGER.info(
        "Preprocessing complete. A(train/test)=%s/%s, B(train/test)=%s/%s",
        dataset_a_train_path,
        dataset_a_test_path,
        dataset_b_train_path,
        dataset_b_test_path,
    )
    return dataset_a_train_path, dataset_b_train_path

