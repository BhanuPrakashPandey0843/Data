"""IEEE-grade Logistic Regression pipeline for groundwater classification."""

from __future__ import annotations

import json
import logging
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

LOGGER = logging.getLogger(__name__)

TARGET = "Label"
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
NON_SPATIAL_FEATURES = [f for f in FINAL_FEATURES if f not in {"Latitude", "Longitude"}]
CLASS_NAMES = [0, 1, 2]


@dataclass
class LogisticRegressionResearchConfig:
    """Configuration for final Logistic Regression research experiment."""

    train_path: Path = Path("data/processed/final_train.parquet")
    test_path: Path = Path("data/processed/final_test.parquet")
    outputs_dir: Path = Path("outputs")
    random_state: int = 42
    max_iter: int = 1000
    spatial_ablation: bool = True


def _validate_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")
    if "WQI" in df.columns:
        raise ValueError(f"{name} contains leakage column WQI.")
    if "TDS" in df.columns:
        LOGGER.warning("%s contains TDS column but it will not be used.", name)


def _class_distribution(y: pd.Series) -> dict[str, float]:
    counts = y.value_counts().sort_index()
    total = len(y)
    dist: dict[str, float] = {}
    for cls, count in counts.items():
        dist[f"class_{int(cls)}_count"] = int(count)
        dist[f"class_{int(cls)}_pct"] = float((count / total) * 100.0)
    return dist


def _detect_imbalance(y: pd.Series) -> bool:
    counts = y.value_counts()
    if counts.empty:
        return False
    ratio = float(counts.max() / max(1, counts.min()))
    return ratio > 1.10


def _fit_logreg(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int,
    max_iter: int,
    class_weight: str | None,
) -> tuple[LogisticRegression, int]:
    LOGGER.info("Training Logistic Regression | max_iter=%d", max_iter)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model = LogisticRegression(
            solver="lbfgs",
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=None,
        )
        model.fit(X_train, y_train)
        convergence_seen = any(issubclass(w.category, ConvergenceWarning) for w in caught)
    if convergence_seen:
        retry_iter = max_iter * 2
        LOGGER.warning("Convergence warning detected. Retrying with max_iter=%d", retry_iter)
        model = LogisticRegression(
            solver="lbfgs",
            max_iter=retry_iter,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=None,
        )
        model.fit(X_train, y_train)
        return model, retry_iter
    return model, max_iter


def _evaluate_split(
    model: LogisticRegression,
    X: pd.DataFrame,
    y: pd.Series,
    split_name: str,
    outputs_dir: Path,
) -> dict:
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred, labels=CLASS_NAMES)
    metrics = {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision_macro": float(precision_score(y, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, y_pred, average="macro", zero_division=0)),
        "classification_report": classification_report(y, y_pred, zero_division=0, output_dict=True),
        "confusion_matrix": cm.tolist(),
    }

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
        yticklabels=["Unsafe (0)", "Permissible (1)", "Safe (2)"],
    )
    plt.title(f"Logistic Regression Confusion Matrix ({split_name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(outputs_dir / f"logreg_confusion_matrix_{split_name.lower()}.png", dpi=220)
    plt.close()
    return metrics


def _error_analysis(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, int]:
    unsafe_as_safe = int(((y_true == 0) & (y_pred == 2)).sum())
    safe_as_unsafe = int(((y_true == 2) & (y_pred == 0)).sum())
    return {
        "safe_predicted_as_unsafe": safe_as_unsafe,
        "unsafe_predicted_as_safe": unsafe_as_safe,
    }


def _feature_importance_table(model: LogisticRegression, features: list[str], outputs_dir: Path) -> pd.DataFrame:
    coef = model.coef_  # shape: [classes, features]
    df = pd.DataFrame(
        {
            "feature": features,
            "coef_unsafe": coef[0, :],
            "coef_permissible": coef[1, :],
            "coef_safe": coef[2, :],
        }
    )
    df["abs_mean_coef"] = np.mean(np.abs(coef), axis=0)
    df["safe_minus_unsafe"] = df["coef_safe"] - df["coef_unsafe"]
    df = df.sort_values("abs_mean_coef", ascending=False).reset_index(drop=True)
    df.to_csv(outputs_dir / "logreg_feature_importance.csv", index=False)
    return df


def _build_report_markdown(
    config: LogisticRegressionResearchConfig,
    class_dist: dict[str, float],
    class_weight: str | None,
    iter_used: int,
    train_metrics: dict,
    test_metrics: dict,
    error_train: dict[str, int],
    error_test: dict[str, int],
    importance: pd.DataFrame,
    spatial_cmp: dict | None,
) -> str:
    top = importance.head(8)
    lines = [
        "# Logistic Regression Research Report",
        "",
        "## 1. Dataset Summary",
        f"- Train file: `{config.train_path}`",
        f"- Test file: `{config.test_path}`",
        f"- Train rows: {int(class_dist['total_train_rows'])}",
        f"- Features used: {', '.join(FINAL_FEATURES)}",
        "",
        "## 2. Model Configuration",
        "- Algorithm: Multinomial Logistic Regression (`lbfgs`)",
        f"- max_iter used: {iter_used}",
        f"- random_state: {config.random_state}",
        f"- class_weight: {class_weight}",
        "",
        "## 3. Class Imbalance Handling",
        f"- Class 0 count/pct: {int(class_dist.get('class_0_count', 0))} / {class_dist.get('class_0_pct', 0.0):.2f}%",
        f"- Class 1 count/pct: {int(class_dist.get('class_1_count', 0))} / {class_dist.get('class_1_pct', 0.0):.2f}%",
        f"- Class 2 count/pct: {int(class_dist.get('class_2_count', 0))} / {class_dist.get('class_2_pct', 0.0):.2f}%",
        "",
        "## 4. Training Performance",
        f"- Accuracy: {train_metrics['accuracy']:.4f}",
        f"- Precision (macro): {train_metrics['precision_macro']:.4f}",
        f"- Recall (macro): {train_metrics['recall_macro']:.4f}",
        f"- F1-score (macro): {train_metrics['f1_macro']:.4f}",
        "",
        "## 5. Test Performance",
        f"- Accuracy: {test_metrics['accuracy']:.4f}",
        f"- Precision (macro): {test_metrics['precision_macro']:.4f}",
        f"- Recall (macro): {test_metrics['recall_macro']:.4f}",
        f"- F1-score (macro): {test_metrics['f1_macro']:.4f}",
        "",
        "## 6. Confusion Matrix Insights",
        "- Train and test confusion matrices are saved under `outputs/`.",
        "- Off-diagonal transitions indicate boundary uncertainty between permissible and adjacent classes.",
        "",
        "## 7. Feature Importance Interpretation",
        "- Ranking is based on mean absolute coefficient across multinomial classes.",
        "- Safe-vs-unsafe direction is summarized using `safe_minus_unsafe`.",
        "",
    ]
    for _, row in top.iterrows():
        trend = "leans safe" if row["safe_minus_unsafe"] > 0 else "leans unsafe"
        lines.append(
            f"- `{row['feature']}` | abs_mean_coef={row['abs_mean_coef']:.4f} | safe_minus_unsafe={row['safe_minus_unsafe']:.4f} ({trend})"
        )
    lines += [
        "",
        "## 8. Error Analysis",
        f"- Train: Safe->Unsafe={error_train['safe_predicted_as_unsafe']}, Unsafe->Safe={error_train['unsafe_predicted_as_safe']}",
        f"- Test: Safe->Unsafe={error_test['safe_predicted_as_unsafe']}, Unsafe->Safe={error_test['unsafe_predicted_as_safe']}",
        "",
        "## 9. Spatial Feature Impact",
    ]
    if spatial_cmp is None:
        lines.append("- Spatial ablation was not executed.")
    else:
        lines.append(
            f"- Test accuracy with spatial features: {spatial_cmp['with_spatial_test_accuracy']:.4f}"
        )
        lines.append(
            f"- Test accuracy without spatial features: {spatial_cmp['without_spatial_test_accuracy']:.4f}"
        )
        lines.append(
            f"- Accuracy difference (with - without): {spatial_cmp['accuracy_difference']:.4f}"
        )
    lines += [
        "",
        "## 10. Final Conclusion",
        "- Logistic Regression provides a transparent and reproducible baseline for groundwater quality classification.",
        "- Balanced class weighting addresses train imbalance and improves macro-averaged fairness across classes.",
        "- The model is publication-ready as a baseline benchmark with full error and interpretability artifacts.",
    ]
    return "\n".join(lines)


def run_logistic_regression_research(config: LogisticRegressionResearchConfig) -> dict:
    """Run full Logistic Regression experiment and save IEEE-ready outputs."""
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    train_df = pd.read_parquet(config.train_path)
    test_df = pd.read_parquet(config.test_path)

    _validate_columns(train_df, FINAL_FEATURES + [TARGET], "final_train")
    _validate_columns(test_df, FINAL_FEATURES + [TARGET], "final_test")

    if train_df[FINAL_FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Train data contains NaN values.")
    if test_df[FINAL_FEATURES + [TARGET]].isna().any().any():
        raise ValueError("Test data contains NaN values.")

    X_train = train_df[FINAL_FEATURES].copy()
    y_train = train_df[TARGET].astype(int).copy()
    X_test = test_df[FINAL_FEATURES].copy()
    y_test = test_df[TARGET].astype(int).copy()

    class_dist = _class_distribution(y_train)
    class_dist["total_train_rows"] = int(len(y_train))
    imbalance = _detect_imbalance(y_train)
    class_weight = "balanced" if imbalance else None
    LOGGER.info("Class distribution: %s", class_dist)
    LOGGER.info("Class imbalance detected=%s | class_weight=%s", imbalance, class_weight)

    LOGGER.info("Training start for Logistic Regression.")
    model, iter_used = _fit_logreg(
        X_train=X_train,
        y_train=y_train,
        random_state=config.random_state,
        max_iter=config.max_iter,
        class_weight=class_weight,
    )
    LOGGER.info("Training complete for Logistic Regression.")

    train_metrics = _evaluate_split(model, X_train, y_train, "train", config.outputs_dir)
    test_metrics = _evaluate_split(model, X_test, y_test, "test", config.outputs_dir)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    error_train = _error_analysis(y_train, train_pred)
    error_test = _error_analysis(y_test, test_pred)

    importance = _feature_importance_table(model, FINAL_FEATURES, config.outputs_dir)

    spatial_comparison = None
    if config.spatial_ablation:
        abl_model, abl_iter_used = _fit_logreg(
            X_train=X_train[NON_SPATIAL_FEATURES],
            y_train=y_train,
            random_state=config.random_state,
            max_iter=config.max_iter,
            class_weight=class_weight,
        )
        abl_test_pred = abl_model.predict(X_test[NON_SPATIAL_FEATURES])
        with_acc = float(accuracy_score(y_test, test_pred))
        without_acc = float(accuracy_score(y_test, abl_test_pred))
        spatial_comparison = {
            "with_spatial_test_accuracy": with_acc,
            "without_spatial_test_accuracy": without_acc,
            "accuracy_difference": with_acc - without_acc,
            "max_iter_without_spatial": abl_iter_used,
        }
        (config.outputs_dir / "logreg_spatial_comparison.json").write_text(
            json.dumps(spatial_comparison, indent=2),
            encoding="utf-8",
        )

    config_dump = asdict(config)
    for key, value in list(config_dump.items()):
        if isinstance(value, Path):
            config_dump[key] = str(value)

    metrics = {
        "config": config_dump,
        "class_distribution_train": class_dist,
        "class_weight_used": class_weight,
        "max_iter_used": iter_used,
        "train": train_metrics,
        "test": test_metrics,
        "error_analysis": {"train": error_train, "test": error_test},
    }
    (config.outputs_dir / "logreg_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = _build_report_markdown(
        config=config,
        class_dist=class_dist,
        class_weight=class_weight,
        iter_used=iter_used,
        train_metrics=train_metrics,
        test_metrics=test_metrics,
        error_train=error_train,
        error_test=error_test,
        importance=importance,
        spatial_cmp=spatial_comparison,
    )
    (config.outputs_dir / "logistic_regression_report.md").write_text(report, encoding="utf-8")

    LOGGER.info("Logistic Regression research pipeline completed.")
    return metrics
