"""Data cleaning module for CGWB groundwater datasets (2019-2023)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

FINAL_COLUMNS = [
    "Well_ID",
    "State",
    "District",
    "Latitude",
    "Longitude",
    "Year",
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
    "TDS",
    "SiO2",
]


@dataclass
class DataCleaningConfig:
    """Configuration for data cleaning stage."""

    input_dir: Path
    output_path: Path
    test_output_path: Path | None = None
    profile_output_path: Path | None = None


def _normalize_name(name: str) -> str:
    text = str(name).strip().lower().replace("μ", "u")
    normalized = re.sub(r"[^a-z0-9]+", "", text)
    return normalized


def _build_column_mapping(columns: list[str]) -> dict[str, str]:
    aliases: dict[str, set[str]] = {
        "Well_ID": {"wellid", "gemsid", "gems_id", "sno", "slno", "serialnumber"},
        "State": {"state"},
        "District": {"district"},
        "Latitude": {"latitude", "lat"},
        "Longitude": {"longitude", "long", "lon"},
        "Year": {"year"},
        "pH": {"ph"},
        "EC": {"ec", "ecinuscm", "conductivity"},
        "CO3": {"co3", "carbonate"},
        "HCO3": {"hco3", "bicarbonate"},
        "Cl": {"cl", "chloride"},
        "SO4": {"so4", "sulfate", "sulphate"},
        "NO3": {"no3", "nitrate"},
        "PO4": {"po4", "phosphate"},
        "TH": {"th", "totalhardness", "hardness"},
        "Ca": {"ca", "calcium"},
        "Mg": {"mg", "magnesium"},
        "Na": {"na", "sodium"},
        "K": {"k", "potassium"},
        "F": {"f", "fluoride"},
        "TDS": {"tds", "totaldissolvedsolids"},
        "SiO2": {"sio2", "silica"},
    }
    mapping: dict[str, str] = {}
    for col in columns:
        key = _normalize_name(col)
        mapped = None
        for canonical, values in aliases.items():
            if key in values:
                mapped = canonical
                break
        if mapped is None:
            # Fallback pattern matching for unit-bearing headers.
            if key.startswith("ec"):
                mapped = "EC"
            elif key.startswith("co3"):
                mapped = "CO3"
            elif key.startswith("hco3"):
                mapped = "HCO3"
            elif key.startswith("cl"):
                mapped = "Cl"
            elif key.startswith("so4"):
                mapped = "SO4"
            elif key.startswith("no3"):
                mapped = "NO3"
            elif key.startswith("po4"):
                mapped = "PO4"
            elif key.startswith("totalhardness") or key == "th":
                mapped = "TH"
            elif key.startswith("ca"):
                mapped = "Ca"
            elif key.startswith("mg"):
                mapped = "Mg"
            elif key.startswith("na"):
                mapped = "Na"
            elif key == "k" or key.startswith("kmg"):
                mapped = "K"
            elif key == "f" or key.startswith("fmg"):
                mapped = "F"
            elif key.startswith("tds"):
                mapped = "TDS"
            elif key.startswith("sio2") or key.startswith("silica"):
                mapped = "SiO2"
        if mapped:
            mapping[col] = mapped
    return mapping


def _read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        return pd.read_csv(path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError(f"Unsupported file type for {path}")


def _parse_bdl_and_numeric(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip()
    if not text:
        return np.nan
    text = text.replace(",", "")
    if text.startswith("<"):
        text = text[1:].strip()
    text = re.sub(r"[^\d\.\-]+", "", text)
    if text in {"", "-", ".", "-."}:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def _dms_to_decimal(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        return float(value)
    text = str(value).strip()
    if not text:
        return np.nan
    quick = _parse_bdl_and_numeric(text)
    if not np.isnan(quick):
        return quick
    cleaned = re.sub(r"[^\d\.\-]+", " ", text).strip()
    parts = [p for p in cleaned.split() if p]
    if not parts:
        return np.nan
    try:
        deg = float(parts[0])
        minute = float(parts[1]) if len(parts) > 1 else 0.0
        second = float(parts[2]) if len(parts) > 2 else 0.0
        sign = -1.0 if "-" in parts[0] else 1.0
        return sign * (abs(deg) + minute / 60.0 + second / 3600.0)
    except ValueError:
        return np.nan


def _fix_coordinate_swap(df: pd.DataFrame) -> pd.DataFrame:
    lat = df["Latitude"].copy()
    lon = df["Longitude"].copy()
    lat_num = pd.to_numeric(lat, errors="coerce")
    lon_num = pd.to_numeric(lon, errors="coerce")

    invalid_lat = (lat_num.abs() > 90) & (lon_num.abs() <= 90)
    india_swap = (
        (lat_num >= 60)
        & (lat_num <= 100)
        & (lon_num >= 5)
        & (lon_num <= 40)
    )
    swap_mask = (invalid_lat | india_swap).fillna(False)

    df.loc[swap_mask, "Latitude"] = lon_num[swap_mask]
    df.loc[swap_mask, "Longitude"] = lat_num[swap_mask]
    LOGGER.info("Swapped Latitude/Longitude for %d rows.", int(swap_mask.sum()))
    return df


def _standardize_single_dataset(df: pd.DataFrame, default_year: int | None) -> pd.DataFrame:
    source_columns = list(df.columns)
    mapping = _build_column_mapping(source_columns)
    df = df.rename(columns=mapping).copy()

    # Consolidate duplicate columns produced by alias mapping.
    if df.columns.duplicated().any():
        consolidated = {}
        for col in dict.fromkeys(df.columns):
            same = df.loc[:, df.columns == col]
            if same.shape[1] == 1:
                consolidated[col] = same.iloc[:, 0]
            else:
                consolidated[col] = same.bfill(axis=1).iloc[:, 0]
        df = pd.DataFrame(consolidated)

    # Force required columns to exist.
    for col in FINAL_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    # Set year if missing.
    if default_year is not None:
        missing_year = df["Year"].isna() | (df["Year"].astype(str).str.strip() == "")
        df.loc[missing_year, "Year"] = default_year

    numeric_cols = [c for c in FINAL_COLUMNS if c not in {"Well_ID", "State", "District"}]
    for col in numeric_cols:
        if col in {"Latitude", "Longitude"}:
            df[col] = df[col].map(_dms_to_decimal)
        else:
            df[col] = df[col].map(_parse_bdl_and_numeric)

    df = _fix_coordinate_swap(df)
    for col in ["Well_ID", "State", "District"]:
        df[col] = df[col].astype("string")
    return df[FINAL_COLUMNS]


def _extract_year_from_name(path: Path) -> int | None:
    match = re.search(r"(2019|2020|2021|2022|2023)", path.stem)
    if not match:
        return None
    return int(match.group(1))


def _profile_dataframe(df: pd.DataFrame, year: int | str) -> dict[str, Any]:
    profile = {
        "year": year,
        "rows": int(len(df)),
        "missing_ratio": {
            col: float(df[col].isna().mean()) for col in FINAL_COLUMNS if col in df.columns
        },
    }
    return profile


def run_data_cleaning(config: DataCleaningConfig) -> Path:
    """Clean yearly datasets, merge 2019-2022, and write outputs."""
    input_dir = Path(config.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    files = sorted(
        [
            *input_dir.glob("*.csv"),
            *input_dir.glob("*.xlsx"),
            *input_dir.glob("*.xls"),
            *input_dir.glob("*.txt"),
        ]
    )
    if not files:
        raise FileNotFoundError(f"No dataset files found in {input_dir}")

    cleaned_yearly: list[pd.DataFrame] = []
    profile: list[dict[str, Any]] = []

    for path in files:
        try:
            year_hint = _extract_year_from_name(path)
            raw_df = _read_table(path)
            cleaned_df = _standardize_single_dataset(raw_df, year_hint)
            cleaned_yearly.append(cleaned_df)
            year_label = year_hint if year_hint is not None else "unknown"
            profile.append(_profile_dataframe(cleaned_df, year_label))
            LOGGER.info(
                "Cleaned file %s | rows=%d | inferred_year=%s",
                path.name,
                len(cleaned_df),
                year_label,
            )
        except Exception as exc:  # pragma: no cover - defensive pipeline logging
            LOGGER.exception("Failed to clean file %s: %s", path, exc)
            raise

    all_cleaned = pd.concat(cleaned_yearly, ignore_index=True)
    train_df = all_cleaned[all_cleaned["Year"].isin([2019, 2020, 2021, 2022])].copy()
    test_df = all_cleaned[all_cleaned["Year"] == 2023].copy()

    # Deduplicate only where a true identifier exists; avoid collapsing rows with missing Well_ID.
    train_with_id = train_df[train_df["Well_ID"].notna()].drop_duplicates(
        subset=["Well_ID", "Year"]
    )
    train_without_id = train_df[train_df["Well_ID"].isna()]
    train_df = pd.concat([train_with_id, train_without_id], ignore_index=True)

    test_with_id = test_df[test_df["Well_ID"].notna()].drop_duplicates(
        subset=["Well_ID", "Year"]
    )
    test_without_id = test_df[test_df["Well_ID"].isna()]
    test_df = pd.concat([test_with_id, test_without_id], ignore_index=True)

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(config.output_path, index=False)

    test_output_path = (
        config.test_output_path
        if config.test_output_path is not None
        else config.output_path.parent / "cleaned_2023.parquet"
    )
    test_output_path.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_parquet(test_output_path, index=False)

    profile_output_path = (
        config.profile_output_path
        if config.profile_output_path is not None
        else config.output_path.parent / "cleaning_profile.json"
    )
    profile_output_path.parent.mkdir(parents=True, exist_ok=True)
    with profile_output_path.open("w", encoding="utf-8") as fp:
        json.dump(profile, fp, indent=2)

    LOGGER.info(
        "Cleaning completed. Train rows (2019-2022): %d | Test rows (2023): %d",
        len(train_df),
        len(test_df),
    )
    return config.output_path

